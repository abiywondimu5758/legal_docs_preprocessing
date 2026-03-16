import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------- Paths ----------

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "extracted" / "unicode_bench_decisions_final.json"


# ---------- Load cases ----------

def load_cases() -> List[Dict[str, Any]]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Support either:
    # - {"cases": [...]}  (structure used by extracted bench decisions)
    # - [...]             (raw list of cases)
    if isinstance(data, dict) and "cases" in data:
        return data["cases"]
    if isinstance(data, list):
        return data
    raise ValueError("Unsupported data format in unicode_bench_decisions_final.json")


# ---------- Chunking ----------

def chunk_cases(
    cases: List[Dict[str, Any]],
    *,
    max_chunk_chars: int = 2000,
    overlap_chars: int = 200,
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []

    for i, c in enumerate(cases):
        text = c.get("text", "") or ""

        meta = {
            "case_number": c.get("case_number") or c.get("detected_case_number", ""),
            "date": c.get("date", ""),
            "case_type": c.get("case_type", ""),
            "case_index": i,
        }

        if len(text) <= max_chunk_chars:
            chunks.append({"text": text, **meta})
            continue

        start = 0
        n = len(text)
        while start < n:
            end = min(start + max_chunk_chars, n)
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({"text": chunk_text, **meta})

            if end == n:
                break

            start = end - overlap_chars

    return chunks


# ---------- Embeddings + index ----------

EMBED_MODEL = "intfloat/multilingual-e5-small"


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class VectorIndex:
    """Simple in-memory index with optional case_type filtering and cosine similarity."""

    def __init__(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray, embed_model: SentenceTransformer):
        self.chunks = chunks
        self.embed_model = embed_model
        self.embeddings = np.array(embeddings, dtype=np.float32)
        self.embeddings = np.vstack([normalize(e) for e in self.embeddings])

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        case_type_filters: List[str] | None = None,
        diversify_by_case: bool = True,
        fetch_k: int | None = None,
    ) -> List[Dict[str, Any]]:
        if case_type_filters is None:
            case_type_filters = []
        if fetch_k is None:
            fetch_k = max(top_k * 6, 20)

        q = self.embed_model.encode(["query: " + query], normalize_embeddings=True)[0]

        candidate_idx = list(range(len(self.chunks)))
        if case_type_filters:
            filtered = [
                i
                for i in candidate_idx
                if (self.chunks[i].get("case_type") or "") in case_type_filters
            ]
            if len(filtered) >= top_k:
                candidate_idx = filtered

        cand_emb = self.embeddings[candidate_idx]
        scores = cand_emb @ q

        top_local = np.argsort(scores)[::-1][: min(fetch_k, len(candidate_idx))]
        ranked = [candidate_idx[i] for i in top_local]

        results: List[Dict[str, Any]] = []
        seen_cases = set()
        for i in ranked:
            rec = {
                "text": self.chunks[i]["text"],
                "case_number": self.chunks[i]["case_number"],
                "date": self.chunks[i]["date"],
                "case_type": self.chunks[i]["case_type"],
                "score": float(self.embeddings[i] @ q),
            }
            if diversify_by_case:
                key = rec["case_number"]
                if key in seen_cases:
                    continue
                seen_cases.add(key)
            results.append(rec)
            if len(results) >= top_k:
                break

        return results


def guess_case_type_filters(question: str) -> List[str]:
    """Heuristic: steer retrieval toward relevant case types."""
    q = question.replace(" ", "")
    filters: List[str] = []
    if ("ስራ" in q or "ሰራ" in q or "ሠራ" in q) or ("ውል" in q and "ስራ" in q):
        filters.append("የስራ ክርክር")
    if "ማይንቀሳቀስ" in q or "ቤት" in q or "ሽያጭ" in q:
        filters.append("የማይንቀሳቀስ ንብረት ሽያጭ ውል")
    if "ኪራይ" in q or "ንብረት" in q:
        filters.append("የንብረት ክርክር")
    return filters


def build_index() -> Tuple[List[Dict[str, Any]], np.ndarray, VectorIndex, SentenceTransformer]:
    cases = load_cases()
    chunks = chunk_cases(cases, max_chunk_chars=2000, overlap_chars=200)

    embed_model = SentenceTransformer(EMBED_MODEL)
    chunk_texts = ["passage: " + c["text"] for c in chunks]
    embeddings = embed_model.encode(
        chunk_texts,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    index = VectorIndex(chunks, embeddings, embed_model)
    return chunks, embeddings, index, embed_model


# ---------- Generator model + RAG ----------

GEN_MODEL = "rasyosef/Llama-3.2-400M-Amharic-Instruct"


def load_generator():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    # Same as notebook. This model repo only has tokenizer.json (no tokenizer.model).
    # If you see ModelWrapper error, use tokenizers==0.15.2 in requirements (older parser).
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype=dtype)
    model.to(device)

    max_tokens = int(getattr(model.config, "max_position_embeddings", 1024) or 1024)
    return tokenizer, model, device, max_tokens


def _chat_to_prompt(messages: List[Dict[str, str]], tokenizer) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = "\n".join([f"{m['role']}\n{m['content']}" for m in messages])
        return text + "\nassistant\n"


def _token_len(messages: List[Dict[str, str]], tokenizer) -> int:
    prompt = _chat_to_prompt(messages, tokenizer)
    return len(tokenizer(prompt, add_special_tokens=True).input_ids)


def format_citation(rec: Dict[str, Any]) -> str:
    return f"[መ/ቁ. {rec['case_number']}, ቀን: {rec['date']}, ዓይነት: {rec['case_type']}]"


def build_rag_messages(
    question: str,
    retrieved: List[Dict[str, Any]],
    max_input_tokens: int,
    tokenizer,
) -> Tuple[List[Dict[str, str]], List[str]]:
    header = (
        "አንተ የሕግ ረዳት ነህ። ከታች ያሉ ሰነዶችን ብቻ ተመስርተህ ለጠያቂው የሕግ ምክር እና ማብራሪያ በተፈጥሯዊ ሁኔታ ስጥ።\n"
        "ሁል ጊዜ ጠያቂውን \"እርስዎ\" በማለት በሁለተኛ ሰው አመለካከት ይመልሱ፤ እርስዎን እንደ ጉዳዩ ተከራካሪ አትናገር (\"እኔ ተባረርኩ\" ወዘተ አትበል)።\n\n"
        "መውጫ ቅርጽ (በትክክል ተከተል):\n"
        "1) መደምደሚያ: ለጥያቄው አጠቃላይ መልስ (2–3 ሐረግ)\n"
        "2) ትንታኔ: የሕጉ መሠረቶችን በነጥብ ቅርጽ (ቢያንስ 5 ነጥቦች)\n"
        "3) ምንጮች: በመ/ቁ + ቀን + ዓይነት ዝርዝር\n\n"
        "አስፈላጊ መመሪያዎች:\n"
        "- በትንታኔ ውስጥ ቢያንስ 2 ጊዜ በመልኩ ጥቀስ: በመ/ቁ {case_number} (ቀን: {date}, ዓይነት: {case_type}) መሠረት ...\n"
        "- ከተሰጠው ሰነድ ውጪ ነገር አታክል፤ ራስህን እንደ ክርክሩ ተካፋይ አትገልጽ።\n\n"
        "የይዘት መጣያ (ከጥቀስ ጋር):\n"
    )

    context_blocks: List[str] = []
    for r in retrieved:
        block = f"{format_citation(r)}\n{r['text']}"
        candidate_blocks = context_blocks + [block]
        candidate = header + "\n\n---\n\n".join(candidate_blocks) + f"\n\nጥያቄ፡ {question}"
        messages = [{"role": "user", "content": candidate}]
        if _token_len(messages, tokenizer) <= max_input_tokens:
            context_blocks = candidate_blocks
        else:
            break

    final_prompt = header + "\n\n---\n\n".join(context_blocks) + f"\n\nጥያቄ፡ {question}"
    return [{"role": "user", "content": final_prompt}], context_blocks


def generate_from_messages(
    messages: List[Dict[str, str]],
    *,
    tokenizer,
    model,
    max_new_tokens: int = 320,
    min_new_tokens: int = 120,
    do_sample: bool = False,
    temperature: float = 0.4,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    prompt = _chat_to_prompt(messages, tokenizer)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    min_new_tokens = max(0, min(min_new_tokens, max_new_tokens))

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": 3,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})

    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)

    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


class RAGPipeline:
    """High-level wrapper mirroring the notebook's rag_answer()."""

    def __init__(self) -> None:
        self.chunks, self.embeddings, self.index, self.embed_model = build_index()
        self.tokenizer, self.model, self.device, self.model_max_tokens = load_generator()

    def answer(self, question: str, top_k: int = 4, max_new_tokens: int = 320, **gen_kwargs) -> Dict[str, Any]:
        ct_filters = guess_case_type_filters(question)
        retrieved = self.index.search(
            question,
            top_k=max(top_k * 3, 6),
            case_type_filters=ct_filters,
            diversify_by_case=False,
            fetch_k=max(top_k * 20, 40),
        )

        max_ctx = int(getattr(self.model.config, "max_position_embeddings", 1024) or 1024)
        max_input_tokens = max(64, max_ctx - max_new_tokens - 16)

        messages, used_blocks = build_rag_messages(
            question,
            retrieved,
            max_input_tokens=max_input_tokens,
            tokenizer=self.tokenizer,
        )

        answer = generate_from_messages(
            messages,
            tokenizer=self.tokenizer,
            model=self.model,
            max_new_tokens=max_new_tokens,
            min_new_tokens=gen_kwargs.get("min_new_tokens", 140),
            do_sample=gen_kwargs.get("do_sample", False),
            temperature=gen_kwargs.get("temperature", 0.6),
            top_p=gen_kwargs.get("top_p", 0.9),
            repetition_penalty=gen_kwargs.get("repetition_penalty", 1.15),
        )

        seen = set()
        citations: List[Dict[str, Any]] = []
        for r in retrieved:
            block = f"{format_citation(r)}\n{r['text']}"
            if block in used_blocks:
                key = (r["case_number"], r["date"], r["case_type"])
                if key not in seen:
                    seen.add(key)
                    citations.append({"case_number": key[0], "date": key[1], "case_type": key[2]})

        return {"answer": answer, "citations": citations, "retrieved": retrieved}


rag_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline

