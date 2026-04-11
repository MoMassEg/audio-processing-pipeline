from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


logger = logging.getLogger(__name__)

try:
    from groq import Groq
except Exception:  # pragma: no cover - optional runtime dependency
    Groq = None


class GroqService:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        audio_model: str = "whisper-large-v3-turbo",
        summary_output_language: str = "ar",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.audio_model = audio_model
        self.summary_output_language = (summary_output_language or "en").strip().lower()
        self.client = Groq(api_key=api_key) if (api_key and Groq is not None) else None
        self._correction_cache: Dict[str, str] = {}

    def refine_transcript_text(self, text: str, chunk_chars: int = 18000) -> str:
        clean = self._normalize_readable_text(text or "")
        if not clean:
            return ""

        if self.client is None:
            return clean

        parts = self._chunk_text(clean, max(2000, int(chunk_chars)))
        refined_parts: List[str] = []
        output_lang = (self.summary_output_language or "ar").strip().lower()

        for part in parts:
            if output_lang == "ar":
                system = (
                    "أنت محرر تفريغ صوتي عربي دقيق. صحح فقط أخطاء الكلمات الواضحة وعلامات الترقيم "
                    "مع الحفاظ على ترتيب الكلمات والمعنى كما هو."
                )
                user = (
                    "عدّل النص التالي بأقل قدر ممكن:\n"
                    "- لا تضف أي جملة جديدة.\n"
                    "- لا تعد الصياغة.\n"
                    "- لا تشرح أو توسع المعنى.\n"
                    "- غيّر فقط الكلمة الخاطئة إذا كان الخطأ واضحا.\n"
                    "- يمكنك تحسين علامات الترقيم فقط.\n"
                    "- أعد النص العربي فقط.\n\n"
                    f"النص:\n{part}"
                )
            else:
                system = (
                    "You are a strict transcript editor. Fix only clear word mistakes and punctuation while "
                    "preserving the original wording and meaning."
                )
                user = (
                    "Make only minimal edits to the following transcript chunk.\n"
                    "- Do not add new sentences.\n"
                    "- Do not paraphrase.\n"
                    "- Do not explain or expand the meaning.\n"
                    "- Change only clearly wrong words.\n"
                    "- You may improve punctuation only.\n"
                    "- Return cleaned text only.\n\n"
                    f"Text:\n{part}"
                )

            response = self._chat(system=system, user=user, temperature=0.1, max_tokens=2200)
            cleaned = self._normalize_readable_text(response or part)
            cleaned = self._coerce_minimal_edit(part, cleaned, readable=True)
            if output_lang == "ar" and not self._has_arabic(cleaned):
                cleaned = part
            refined_parts.append(cleaned)

        merged = "\n\n".join(part for part in refined_parts if part).strip()
        return merged or clean

    def correct_arabic_text(self, text: str, with_diacritics: bool = False) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        cached = self._correction_cache.get(text)
        if cached is not None:
            return cached

        if self.client is None:
            normalized = self._normalize_spacing(text)
            self._correction_cache[text] = normalized
            return normalized

        system = (
            "You are an Arabic ASR correction editor. Fix only clear word mistakes and punctuation. "
            "Do not paraphrase, explain, expand, or add extra sentences. Keep the original wording and "
            "word order as much as possible. Return only the minimally corrected Arabic text."
        )
        if with_diacritics:
            system += " Add diacritics only when they remove ambiguity."

        prompt = (
            "Raw text:\n"
            f"{text}\n\n"
            "Rules:\n"
            "- Do not add any explanatory text.\n"
            "- Do not add new sentences.\n"
            "- Only replace clearly mistaken words.\n"
            "- You may add punctuation.\n\n"
            "Return only the corrected Arabic text."
        )
        response = self._chat(system=system, user=prompt, temperature=0.0, max_tokens=1024)
        corrected = self._coerce_minimal_edit(text, response or text)
        self._correction_cache[text] = corrected
        return corrected

    def correct_arabic_text_batch(
        self,
        texts: List[str],
        batch_size: int = 24,
        with_diacritics: bool = False,
    ) -> List[str]:
        outputs = [""] * len(texts)
        pending_indices: List[int] = []

        for idx, raw in enumerate(texts):
            text = (raw or "").strip()
            if not text:
                outputs[idx] = ""
                continue

            cached = self._correction_cache.get(text)
            if cached is not None:
                outputs[idx] = cached
            else:
                pending_indices.append(idx)

        if not pending_indices:
            return outputs

        for start in range(0, len(pending_indices), max(1, batch_size)):
            chunk_indices = pending_indices[start : start + max(1, batch_size)]
            chunk_texts = [texts[i] for i in chunk_indices]

            corrected_chunk = self._correct_batch_chunk(chunk_texts, with_diacritics=with_diacritics)
            if len(corrected_chunk) != len(chunk_texts):
                corrected_chunk = [self._normalize_spacing(t) for t in chunk_texts]

            for local_idx, global_idx in enumerate(chunk_indices):
                source = (chunk_texts[local_idx] or "").strip()
                corrected = self._normalize_spacing(corrected_chunk[local_idx] or source)
                outputs[global_idx] = corrected
                if source:
                    self._correction_cache[source] = corrected

        return outputs

    def summarize(
        self,
        segments: List[Dict[str, Any]],
        length: str = "medium",
        source_text: str = "",
    ) -> str:
        corrected_lines = []
        for seg in segments:
            text = (seg.get("corrected_text") or "").strip()
            if not text:
                continue
            corrected_lines.append(text)

        base_text = (source_text or "").strip()
        if not base_text:
            base_text = "\n".join(corrected_lines).strip()

        if not base_text:
            return self._fallback_summary(segments, length, source_text="")

        if self.client is None:
            return self._fallback_summary(segments, length, source_text=base_text)

        # Keep prompt size bounded - intelligently truncate at word boundary
        if len(base_text) > 12000:
            base_text = self._intelligent_truncate(base_text, 12000)

        output_lang = (self.summary_output_language or "ar").strip().lower()
        size_hint_ar = {
            "short": "ملخص قصير جدا من 3 إلى 5 أسطر فقط",
            "medium": "ملخص متوسط في فقرتين (4-6 أسطر)",
            "long": "ملخص مفصل مع 3-4 نقاط رئيسية واضحة",
        }.get(length, "ملخص متوسط في فقرتين")

        size_hint_en = {
            "short": "very short summary in 3-5 lines maximum",
            "medium": "medium summary in 2 focused paragraphs (4-6 lines)",
            "long": "detailed summary with 3-4 key points and roles",
        }.get(length, "medium summary in 2 paragraphs")

        if output_lang == "ar":
            system = (
                "You are an accurate transcript summarizer.\n"
                "Rules:\n"
                "1. Use only facts present in the transcript.\n"
                "2. Do not invent details or assumptions.\n"
                "3. Remove filler/repetition and keep key points.\n"
                "4. If the transcript is noisy or unclear, mention only clearly supported points.\n"
                "5. Return concise Arabic summary text only."
            )
            user = (
                f"Summarize this transcript as: {size_hint_ar}.\n"
                "IMPORTANT: Summary must be strictly based on transcript content.\n"
                "RULES:\n"
                "- No external facts\n"
                "- No guessing intentions or emotions unless stated\n"
                "- Focus on concrete events, statements, requests, and outcomes\n"
                "- Output MUST be in Arabic only\n\n"
                f"TEXT TO SUMMARIZE:\n{base_text}\n\n"
                "SUMMARY (Arabic):"
            )
        else:
            language_name = self._language_name(output_lang)
            system = (
                "You are an accurate transcript summarizer.\n"
                "Rules:\n"
                "1. Use only facts present in the transcript.\n"
                "2. Do not invent details or assumptions.\n"
                "3. Remove filler/repetition and keep key points.\n"
                "4. If transcript is noisy/unclear, mention only clearly supported points.\n"
                "5. Return concise summary text only."
            )
            user = (
                f"Summarize this transcript as: {size_hint_en}.\n"
                f"Output must be in {language_name} only.\n"
                "IMPORTANT: Summary must be strictly based on transcript content.\n"
                "RULES:\n"
                "- No external facts\n"
                "- No guessing intentions or emotions unless stated\n"
                "- Focus on concrete events, statements, requests, and outcomes\n\n"
                f"TEXT TO SUMMARIZE:\n{base_text}\n\n"
                f"SUMMARY ({language_name}):"
            )

        summary = self._chat(system=system, user=user, temperature=0.0, max_tokens=800)
        if not summary:
            return self._fallback_summary(segments, length, source_text=base_text)

        summary = self._normalize_spacing(summary)
        if not self._is_usable_summary(summary, base_text, length):
            return self._fallback_summary(segments, length, source_text=base_text)
        if output_lang == "ar" and not self._has_arabic(summary):
            return self._fallback_summary(segments, length, source_text=base_text)

        return summary

    def extract_keywords(self, text: str) -> Dict[str, List[str]]:
        if not text.strip():
            return {"keywords": [], "entities": [], "topics": []}

        if self.client is None:
            terms = self._top_terms(text, limit=10)
            return {"keywords": terms, "entities": [], "topics": terms[:3]}

        system = (
            "Extract Arabic keywords, named entities, and topics. "
            "Return valid JSON only with this shape: "
            '{"keywords": [], "entities": [], "topics": []}'
        )
        response = self._chat(system=system, user=text, temperature=0.1, max_tokens=512)

        if not response:
            terms = self._top_terms(text, limit=10)
            return {"keywords": terms, "entities": [], "topics": terms[:3]}

        parsed = self._parse_json(response)
        if parsed is None:
            terms = self._top_terms(text, limit=10)
            return {"keywords": terms, "entities": [], "topics": terms[:3]}

        return {
            "keywords": [str(x) for x in parsed.get("keywords", [])][:15],
            "entities": [str(x) for x in parsed.get("entities", [])][:15],
            "topics": [str(x) for x in parsed.get("topics", [])][:10],
        }

    def transcribe_audio_file(self, file_path: Path, language: str = "ar") -> str:
        if self.client is None:
            return ""
        if not file_path.exists():
            return ""

        # Groq SDK versions differ in accepted file input types.
        calls = []
        calls.append(
            dict(
                file=file_path,
                model=self.audio_model,
                language=language,
                response_format="json",
            )
        )
        try:
            file_bytes = file_path.read_bytes()
            calls.append(
                dict(
                    file=(file_path.name, file_bytes),
                    model=self.audio_model,
                    language=language,
                    response_format="json",
                )
            )
        except Exception:
            pass

        for payload in calls:
            try:
                response = self.client.audio.transcriptions.create(**payload)
                text = self._parse_transcription_response(response)
                if text:
                    return self._normalize_spacing(text)
            except Exception as exc:
                logger.warning("Groq audio transcription failed with payload variant: %s", exc)

        return ""

    def quick_keywords(self, text: str, limit: int = 8) -> List[str]:
        if not text.strip():
            return []
        return self._top_terms(text, limit=limit)

    def _correct_batch_chunk(self, texts: List[str], with_diacritics: bool = False) -> List[str]:
        if not texts:
            return []

        if self.client is None:
            return [self._normalize_spacing(t) for t in texts]

        system = (
            "You are an Arabic ASR correction editor. Fix only clear word mistakes and punctuation. "
            "Do not paraphrase, explain, expand, or add extra sentences. Return JSON only as an array "
            "of minimally corrected strings in the same order."
        )
        if with_diacritics:
            system += " Add diacritics only when they remove ambiguity."

        numbered_payload = [{"id": i, "text": (text or "")} for i, text in enumerate(texts)]
        user = (
            "Correct each item with minimal edits and return JSON array only.\n"
            "Rules:\n"
            "- Do not add explanatory text.\n"
            "- Do not add new sentences.\n"
            "- Only replace clearly mistaken words.\n"
            "- You may add punctuation.\n"
            f"Input: {json.dumps(numbered_payload, ensure_ascii=False)}\n"
            "Output format example: [\"corrected text 1\", \"corrected text 2\"]"
        )

        response = self._chat(system=system, user=user, temperature=0.0, max_tokens=2200)
        parsed = self._parse_json_array(response)
        if parsed is None:
            return [self._normalize_spacing(t) for t in texts]

        outputs: List[str] = []
        for idx, item in enumerate(parsed):
            source = texts[idx] if idx < len(texts) else ""
            outputs.append(self._coerce_minimal_edit(source, str(item)))
        return outputs

    def _chat(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        if self.client is None:
            return ""

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("Groq request failed: %s", exc)
            return ""

    def _parse_json(self, text: str) -> Dict[str, Any] | None:
        clean = text.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?", "", clean)
            clean = re.sub(r"```$", "", clean).strip()

        try:
            value = json.loads(clean)
            if isinstance(value, dict):
                return value
        except Exception:
            pass

        match = re.search(r"\{.*\}", clean, flags=re.S)
        if not match:
            return None

        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value
        except Exception:
            return None

        return None

    def _parse_transcription_response(self, response: Any) -> str:
        if response is None:
            return ""
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            for key in ("text", "transcript", "prediction"):
                value = response.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            return ""

        text_attr = getattr(response, "text", None)
        if isinstance(text_attr, str) and text_attr.strip():
            return text_attr

        try:
            as_dict = response.model_dump()  # Pydantic model in some SDK builds
            if isinstance(as_dict, dict):
                for key in ("text", "transcript", "prediction"):
                    value = as_dict.get(key)
                    if isinstance(value, str) and value.strip():
                        return value
        except Exception:
            pass

        return ""

    def _parse_json_array(self, text: str) -> List[Any] | None:
        clean = (text or "").strip()
        if not clean:
            return None
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?", "", clean)
            clean = re.sub(r"```$", "", clean).strip()

        try:
            value = json.loads(clean)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for key in ("items", "texts", "results", "output"):
                    maybe = value.get(key)
                    if isinstance(maybe, list):
                        return maybe
        except Exception:
            pass

        match = re.search(r"\[.*\]", clean, flags=re.S)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
            if isinstance(value, list):
                return value
        except Exception:
            return None

        return None

    def _fallback_summary(self, segments: List[Dict[str, Any]], length: str, source_text: str = "") -> str:
        output_lang = (self.summary_output_language or "ar").strip().lower()
        body = source_text.strip()
        if not body:
            body = " ".join(seg.get("corrected_text", "") for seg in segments if seg.get("corrected_text")).strip()
        if not body:
            body = " ".join(seg.get("raw_text", "") for seg in segments if seg.get("raw_text")).strip()

        cleaned = self._clean_summary_source(body)
        if not cleaned:
            if output_lang == "ar":
                return "لا يوجد محتوى نصي كافٍ لإنشاء ملخص موثوق."
            return "There is not enough transcript text to generate a reliable summary."

        return self._extractive_summary(cleaned, length=length, output_lang=output_lang)

    def _is_usable_summary(self, summary: str, source_text: str, length: str) -> bool:
        text = (summary or "").strip()
        source = (source_text or "").strip()
        if not text:
            return False

        if "TEXT TO SUMMARIZE" in text or "SUMMARY (" in text:
            return False

        word_count = len(re.findall(r"[\w\u0600-\u06FF']+", text))
        limit = {"short": 90, "medium": 180, "long": 320}.get(length, 180)
        if word_count > limit:
            return False

        if source:
            source_words = len(re.findall(r"[\w\u0600-\u06FF']+", source))
            if source_words >= 80 and word_count >= source_words * 0.75:
                return False

            normalized_text = re.sub(r"[^\w\u0600-\u06FF]+", " ", text.lower()).strip()
            normalized_source = re.sub(r"[^\w\u0600-\u06FF]+", " ", source.lower()).strip()
            if normalized_text and normalized_source.startswith(normalized_text) and len(normalized_text) > 250:
                return False

        return True

    def _extractive_summary(self, text: str, length: str, output_lang: str) -> str:
        sentences = self._split_into_sentences(text)
        if not sentences:
            if output_lang == "ar":
                return "لا يوجد محتوى واضح كافٍ لإنشاء ملخص."
            return "No clear transcript content was found to summarize."

        target_sentences = {"short": 2, "medium": 4, "long": 6}.get(length, 4)
        target_chars = {"short": 320, "medium": 760, "long": 1300}.get(length, 760)

        tokenized = [self._summary_tokens(sentence) for sentence in sentences]
        freq = Counter(token for row in tokenized for token in row)
        if not freq:
            selected = sentences[: max(1, min(target_sentences, len(sentences)))]
            return self._format_summary(selected, length)

        max_freq = max(freq.values()) or 1
        weights = {token: value / max_freq for token, value in freq.items()}

        scored: List[tuple[int, float]] = []
        for idx, tokens in enumerate(tokenized):
            if not tokens:
                continue
            base = sum(weights.get(token, 0.0) for token in tokens) / (len(tokens) ** 0.55)
            if idx == 0:
                base *= 1.12
            elif idx < 3:
                base *= 1.05
            scored.append((idx, base))

        if not scored:
            selected = sentences[: max(1, min(target_sentences, len(sentences)))]
            return self._format_summary(selected, length)

        picked_indices = [idx for idx, _ in sorted(scored, key=lambda item: item[1], reverse=True)]
        selected_indices: List[int] = []
        selected_sentences: List[str] = []
        seen_norm: set[str] = set()
        char_count = 0

        for idx in picked_indices:
            sentence = sentences[idx]
            normalized = re.sub(r"[^\w\u0600-\u06FF]+", " ", sentence.lower()).strip()
            if not normalized or normalized in seen_norm:
                continue
            if len(normalized.split()) < 3:
                continue
            if not self._is_informative_sentence(sentence):
                continue

            tentative_len = char_count + len(sentence) + (1 if selected_sentences else 0)
            if tentative_len > target_chars:
                continue

            seen_norm.add(normalized)
            selected_indices.append(idx)
            selected_sentences.append(sentence)
            char_count = tentative_len

            if len(selected_sentences) >= target_sentences:
                break

        if not selected_sentences:
            filtered = [sentence for sentence in sentences if self._is_informative_sentence(sentence)]
            if filtered:
                selected_sentences = filtered[: max(1, min(target_sentences, len(filtered)))]
            else:
                selected_sentences = sentences[: max(1, min(target_sentences, len(sentences)))]
            return self._format_summary(selected_sentences, length)

        ordered = [sentences[idx] for idx in sorted(selected_indices)]
        return self._format_summary(ordered, length)

    def _format_summary(self, sentences: List[str], length: str) -> str:
        cleaned = [self._normalize_spacing(sentence) for sentence in sentences if sentence and sentence.strip()]
        if not cleaned:
            return ""

        if length == "long":
            return "\n".join(f"- {sentence}" for sentence in cleaned)

        if length == "medium" and len(cleaned) > 2:
            mid = max(1, len(cleaned) // 2)
            first = " ".join(cleaned[:mid]).strip()
            second = " ".join(cleaned[mid:]).strip()
            if first and second:
                return f"{first}\n\n{second}"

        return " ".join(cleaned).strip()

    def _summary_tokens(self, sentence: str) -> List[str]:
        tokens = re.findall(r"[\w\u0600-\u06FF]{3,}", (sentence or "").lower())
        stopwords = {
            "this",
            "that",
            "with",
            "from",
            "about",
            "there",
            "have",
            "your",
            "been",
            "also",
            "into",
            "they",
            "them",
            "were",
            "على",
            "الى",
            "إلى",
            "في",
            "من",
            "عن",
            "مع",
            "هذا",
            "هذه",
            "ذلك",
            "تلك",
            "كان",
            "كانت",
            "لقد",
            "جدا",
            "بس",
            "يعني",
        }
        return [token for token in tokens if token not in stopwords]

    def _is_informative_sentence(self, sentence: str) -> bool:
        text = self._normalize_spacing(sentence or "")
        if len(text) < 10:
            return False

        letters = re.findall(r"[A-Za-z\u0600-\u06FF]", text)
        if len(letters) < 6:
            return False

        tokens = re.findall(r"[\w\u0600-\u06FF]{2,}", text.lower())
        if len(tokens) < 4:
            return False

        unique_ratio = len(set(tokens)) / max(1, len(tokens))
        if len(tokens) >= 6 and unique_ratio < 0.5:
            return False

        # Reject obvious repeated-word loops from noisy ASR output.
        if re.search(r"\b([\w\u0600-\u06FF]{2,})(?:\s+\1){2,}\b", text, flags=re.I):
            return False

        return True

    def _split_into_sentences(self, text: str) -> List[str]:
        clean = self._clean_summary_source(text)
        if not clean:
            return []

        rough = re.split(r"(?<=[\.\!\?\u061f])\s+|\n+", clean)
        sentences = [self._normalize_spacing(piece) for piece in rough if piece and piece.strip()]
        sentences = [piece for piece in sentences if len(piece) > 8]

        if len(sentences) <= 1:
            commas = re.split(r"[،,;؛]\s*", clean)
            sentences = [self._normalize_spacing(piece) for piece in commas if piece and piece.strip()]
            sentences = [piece for piece in sentences if len(piece) > 10]

        if len(sentences) <= 1:
            words = clean.split()
            if not words:
                return []
            chunk_size = 22
            chunks: List[str] = []
            for idx in range(0, len(words), chunk_size):
                part = " ".join(words[idx : idx + chunk_size]).strip()
                if part:
                    chunks.append(part)
            sentences = chunks

        expanded: List[str] = []
        for sentence in sentences:
            if len(sentence) <= 260:
                expanded.append(sentence)
                continue

            comma_parts = [self._normalize_spacing(piece) for piece in re.split(r"[،,;؛]\s*", sentence)]
            comma_parts = [piece for piece in comma_parts if piece and len(piece) > 12]
            if len(comma_parts) > 1:
                for part in comma_parts:
                    if len(part) <= 220:
                        expanded.append(part)
                        continue
                    part_words = part.split()
                    for idx in range(0, len(part_words), 24):
                        piece = " ".join(part_words[idx : idx + 24]).strip()
                        if len(piece) > 12:
                            expanded.append(piece)
                continue

            words = sentence.split()
            if not words:
                continue
            for idx in range(0, len(words), 28):
                piece = " ".join(words[idx : idx + 28]).strip()
                if len(piece) > 12:
                    expanded.append(piece)

        if expanded:
            sentences = expanded

        deduped: List[str] = []
        seen: set[str] = set()
        for sentence in sentences:
            norm = re.sub(r"[^\w\u0600-\u06FF]+", " ", sentence.lower()).strip()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            deduped.append(sentence)

        return deduped

    def _clean_summary_source(self, text: str) -> str:
        if not text:
            return ""

        lines = []
        for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[ASR model"):
                continue
            line = re.sub(r"\s+", " ", line).strip()
            if len(line) < 2:
                continue
            lines.append(line)

        merged = " ".join(lines).strip()
        merged = re.sub(r"\s+", " ", merged)
        return merged

    @staticmethod
    def _normalize_spacing(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _coerce_minimal_edit(self, source: str, candidate: str, readable: bool = False) -> str:
        source_norm = self._normalize_readable_text(source) if readable else self._normalize_spacing(source)
        candidate_norm = self._normalize_readable_text(candidate) if readable else self._normalize_spacing(candidate)

        if not candidate_norm:
            return source_norm
        if self._has_arabic(source_norm) and not self._has_arabic(candidate_norm):
            return source_norm

        source_tokens = self._lexical_tokens(source_norm)
        candidate_tokens = self._lexical_tokens(candidate_norm)
        if not source_tokens or not candidate_tokens:
            return candidate_norm

        # Reject outputs that look like a rewrite/expansion instead of a minimal correction.
        extra_word_budget = max(2, len(source_tokens) // 5)
        if len(candidate_tokens) > len(source_tokens) + extra_word_budget:
            return source_norm

        extra_tokens = Counter(candidate_tokens) - Counter(source_tokens)
        if sum(extra_tokens.values()) > extra_word_budget:
            return source_norm

        return candidate_norm

    @staticmethod
    def _lexical_tokens(text: str) -> List[str]:
        return re.findall(r"[\w\u0600-\u06FF']+", (text or "").lower())

    @staticmethod
    def _intelligent_truncate(text: str, max_chars: int) -> str:
        """Truncate text at word boundary to avoid cutting mid-sentence or mid-word."""
        if len(text) <= max_chars:
            return text
        
        # Find the last sentence boundary (period, newline) before the limit
        truncated = text[:max_chars]
        
        # Try to find a sentence boundary (period followed by space)
        last_sentence = truncated.rfind(". ")
        if last_sentence > max_chars * 0.7:  # Only if it's reasonably close
            return text[:last_sentence + 1].strip()
        
        # Try to find a paragraph boundary (double newline)
        last_paragraph = truncated.rfind("\n\n")
        if last_paragraph > max_chars * 0.7:
            return text[:last_paragraph].strip()
        
        # Fall back to last space (word boundary)
        last_space = truncated.rfind(" ")
        if last_space > 0:
            return text[:last_space].strip()
        
        return truncated.strip()

    @staticmethod
    def _normalize_readable_text(text: str) -> str:
        clean = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        clean = re.sub(r"[ \t]+", " ", clean)
        clean = re.sub(r"\n{3,}", "\n\n", clean)
        lines = [line.strip() for line in clean.split("\n")]
        lines = [line for line in lines if line]
        return "\n".join(lines).strip()

    @staticmethod
    def _top_terms(text: str, limit: int = 10) -> List[str]:
        tokens = re.findall(r"[\w\u0600-\u06FF]{3,}", text.lower())
        stopwords = {
            "this",
            "that",
            "with",
            "from",
            "about",
            "there",
            "have",
            "your",
            "been",
            "also",
            "على",
            "الى",
            "في",
            "من",
            "عن",
            "مع",
        }
        filtered = [tok for tok in tokens if tok not in stopwords]
        return [word for word, _ in Counter(filtered).most_common(limit)]

    @staticmethod
    def _language_name(code: str) -> str:
        mapping = {
            "en": "English",
            "ar": "Arabic",
            "fr": "French",
            "de": "German",
            "es": "Spanish",
            "it": "Italian",
            "tr": "Turkish",
            "pt": "Portuguese",
        }
        return mapping.get((code or "").strip().lower(), "English")

    @staticmethod
    def _has_arabic(text: str) -> bool:
        return bool(re.search(r"[\u0600-\u06FF]", text or ""))

    @staticmethod
    def _chunk_text(text: str, chunk_chars: int) -> List[str]:
        clean = (text or "").strip()
        if not clean:
            return []
        if len(clean) <= chunk_chars:
            return [clean]

        words = clean.split()
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for word in words:
            add_len = len(word) + (1 if current else 0)
            if current and current_len + add_len > chunk_chars:
                chunks.append(" ".join(current).strip())
                current = [word]
                current_len = len(word)
            else:
                current.append(word)
                current_len += add_len

        if current:
            chunks.append(" ".join(current).strip())
        return chunks
