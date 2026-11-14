"""Sohbet dışı geçit uçlarının türleri, gövde kurucuları ve ayrıştırıcıları.

Karar (`/v1/systemone`), OCR, ses transkripsiyonu, metinden ses, kota, istek
durumu ve Responses API. Senkron ve asenkron istemci aynı fonksiyonları kullanır.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .llm_media import ImageSource, encode_image
from .llm_types import JSON, ResponseMeta, parse_meta


@dataclass(slots=True)
class LLMModelCapabilities:
    """`/v1/models` ve `/v1/models/{model}` yanıtlarının `capabilities` alanı.

    Hangi istek parametresinin bu modelde kabul edildiğini söyler; `400` almadan
    önce denetlemek için kullanılır. Tüm alanlar geriye dönük uyum için `None`
    varsayılanlıdır — eski bir geçit yanıtı bu alanı hiç döndürmeyebilir.
    """

    tools: bool | None = None
    thinking: bool | None = None
    reasoning_effort: bool | None = None
    reasoning_effort_values: list[str] | None = None
    reasoning_effort_aliases: dict[str, str] | None = None
    vision: bool | None = None
    max_images_per_request: int | None = None
    response_format: bool | None = None
    seed: bool | None = None
    top_k: bool | None = None
    stop: bool | None = None


@dataclass(slots=True)
class LLMModel:
    """`/v1/models` kaydı (`models()`) ya da `/v1/models/{model}` tekil kaydı (`get_model()`).

    `task` uç seçimini belirler: decision -> `decide()`, ocr -> `ocr()` ...
    `context_length`, `default_max_output_tokens`, `capabilities`, `precision` hem
    liste hem detay ucundan gelir; eski bir geçit sürümü bunları döndürmezse `None`
    kalır (geriye dönük uyumlu).
    """

    id: str
    task: str = "chat"
    modalities: list[str] = field(default_factory=lambda: ["text"])
    owned_by: str = "evren"
    created: int = 0
    pricing: JSON | None = None
    context_length: int | None = None
    default_max_output_tokens: int | None = None
    capabilities: LLMModelCapabilities | None = None
    precision: str | None = None


@dataclass(slots=True)
class DecisionResult:
    """`decide()` sonucu. `answers` soru kimliğine göre ham yanıtları tutar."""

    answers: dict[str, JSON]
    model: str
    usage: JSON = field(default_factory=dict)
    id: str | None = None
    raw: JSON = field(default_factory=dict)
    meta: ResponseMeta = field(default_factory=ResponseMeta)

    @property
    def request_id(self) -> str | None:
        return self.meta.request_id

    def choice(self, question: str) -> str | None:
        value = self.answers.get(question, {}).get("choice")
        return None if value is None else str(value)

    def noul(self, question: str) -> float | None:
        """Evet olasılığı (0-1)."""
        value = self.answers.get(question, {}).get("noul")
        return None if value is None else float(value)

    def score(self, question: str) -> float | None:
        value = self.answers.get(question, {}).get("score")
        return None if value is None else float(value)

    def probabilities(self, question: str) -> dict[str, float]:
        probs = self.answers.get(question, {}).get("probabilities") or {}
        return {str(k): float(v) for k, v in probs.items()}


@dataclass(slots=True)
class DecisionBatchResult:
    results: list[DecisionResult]
    usage: JSON = field(default_factory=dict)
    id: str | None = None
    meta: ResponseMeta = field(default_factory=ResponseMeta)


@dataclass(slots=True)
class OcrResult:
    text: str
    model: str
    meta: ResponseMeta = field(default_factory=ResponseMeta)


@dataclass(slots=True)
class Transcription:
    """`text` her biçimde dolu; `srt` istendiyse altyazı metnidir. `raw` yalnız JSON biçimlerinde dolar."""

    text: str
    raw: JSON = field(default_factory=dict)
    media_id: str | None = None
    meta: ResponseMeta = field(default_factory=ResponseMeta)

    @property
    def segments(self) -> list[JSON]:
        return list(self.raw.get("segments") or [])


@dataclass(slots=True)
class SpeechResult:
    """`/v1/audio/speech` çıktısı. `audio` istenen biçimde ikili sestir; `pcm` 16 bit mono."""

    audio: bytes
    format: str
    sample_rate: int = 48000
    chunks: int = 1
    request_id: str | None = None

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            fh.write(self.audio)


@dataclass(slots=True)
class QuotaStatus:
    """5 dk'lık kayan pencere + günlük tavan + kredi durumu (`/v1/quota`).

    `concurrency_limit` ve `concurrent_requests` hesabın tüm modellerdeki eşzamanlı
    istek sınırı ve o anki kullanımıdır; `model=` verilmeden de döner. `model_*`
    alanları ve `fair_share_active` yalnız `quota(model=...)` ile dolar.
    `model_concurrency_limit` model yoğunken hesabın o modeldeki payıdır; `None`
    ise yalnız `concurrency_limit` geçerlidir.
    """

    level: str
    remaining_cr: float
    held_cr: float
    used_tokens: int | None = None
    cap: int | None = None
    window_minutes: int | None = None
    reset_at: str | None = None
    usage_ratio: float | None = None
    daily_used_tokens: int | None = None
    daily_limit_tokens: int | None = None
    daily_remaining_tokens: int | None = None
    daily_reset_at: str | None = None
    concurrency_limit: int | None = None
    concurrent_requests: int | None = None
    model: str | None = None
    model_concurrent_requests: int | None = None
    model_concurrency_limit: int | None = None
    fair_share_active: bool | None = None


@dataclass(slots=True)
class RequestStatus:
    """Bir isteğin yürütme ve ücret durumu; yanıt gövdesi burada dönmez."""

    request_id: str
    execution_terminal: str
    charge_terminal: bool
    is_billing_pending: bool
    state_version: int
    collected_cr: float | None = None
    outstanding_cr: float | None = None
    collection_state: str | None = None


@dataclass(slots=True)
class ResponseResult:
    """Responses API (`/v1/responses`) sonucu. `output_text` mesaj parçalarının birleşimidir."""

    id: str | None
    output_text: str
    model: str
    output: list[JSON] = field(default_factory=list)
    usage: JSON = field(default_factory=dict)
    previous_response_id: str | None = None
    raw: JSON = field(default_factory=dict)
    meta: ResponseMeta = field(default_factory=ResponseMeta)


@dataclass(slots=True)
class TermsStatus:
    """`/v1/terms/status` kaydı. Şartlar kabul edilmeden geçit her çağrıya 403 döner."""

    current_version: int
    accepted: bool
    is_material: bool | None = None
    doc_path: str | None = None

    @property
    def needs_accept(self) -> bool:
        """`True` ise ilk çağrıdan önce `accept_terms()` gerekir."""
        return not self.accepted


@dataclass(slots=True)
class TermsAcceptance:
    """`accept_terms()` sonucu."""

    accepted_version: int
    accepted_at: str | None = None


@dataclass(slots=True)
class ModerationVerdict:
    """Tek bir metnin denetim kararı.

    `scores` olasılık değildir; denetim modeli kesin karar verir: 1.0 sakıncalı,
    0.5 tartışmalı, 0.0 temiz. `evren` modelin ham kararını ve kendi kategorilerini taşır.
    """

    flagged: bool
    categories: dict[str, bool] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    evren: JSON = field(default_factory=dict)


@dataclass(slots=True)
class ModerationResult:
    """`/v1/moderations` sonucu. `results` girdideki metin sırasıyla eşleşir.

    Tek metinlik çağrıda `categories`/`scores` doğrudan o metnin kararıdır;
    `flagged` herhangi bir metin sakıncalıysa `True` olur.
    """

    model: str
    results: list[ModerationVerdict] = field(default_factory=list)
    id: str | None = None
    meta: ResponseMeta = field(default_factory=ResponseMeta)

    @property
    def flagged(self) -> bool:
        return any(r.flagged for r in self.results)

    @property
    def categories(self) -> dict[str, bool]:
        return self.results[0].categories if self.results else {}

    @property
    def scores(self) -> dict[str, float]:
        return self.results[0].scores if self.results else {}

    @property
    def request_id(self) -> str | None:
        return self.meta.request_id


@dataclass(slots=True)
class ResponseInputItems:
    """`GET /v1/responses/{id}/input_items` — o turda gönderilen girdi ögeleri, sayfalı."""

    items: list[JSON] = field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False
    raw: JSON = field(default_factory=dict)


@dataclass(slots=True)
class InputTokensResult:
    """`POST /v1/responses/input_tokens` sonucu — ücretsiz uç, günlük kotaya yazılmaz.

    `instructions` ve fonksiyon araçlarının şemaları da sayılır; `previous_response_id`
    verilirse zincirin tamamı hesaba katılır. Sonuç asıl yanıttaki
    `usage.input_tokens` ile birebir eşleşir. `auto` ile çalışmaz; somut model adı gerekir.
    """

    input_tokens: int
    raw: JSON = field(default_factory=dict)


def decision_body(
    model: str, state: Any, questions: JSON, images: Iterable[ImageSource] | None, extra: JSON,
) -> JSON:
    body: JSON = {**extra, "model": model, "state": state, "questions": questions}
    if images:
        body["images"] = [encode_image(img) for img in images]
    return body


def transcription_form(
    model: str, language: str | None, prompt: str | None, response_format: str, temperature: float,
) -> dict[str, str]:
    form = {"model": model, "response_format": response_format, "temperature": str(temperature)}
    if language:
        form["language"] = language
    if prompt:
        form["prompt"] = prompt
    return form


def speech_body(
    model: str, text: str, voice: str, response_format: str, speed: float, instructions: str | None,
) -> JSON:
    body: JSON = {"model": model, "input": text, "voice": voice, "response_format": response_format, "speed": speed}
    if instructions:
        body["instructions"] = instructions
    return body


def parse_speech(resp: httpx.Response, response_format: str) -> SpeechResult:
    return SpeechResult(
        audio=resp.content, format=response_format,
        sample_rate=int(resp.headers.get("X-Evren-Audio-Sample-Rate") or 48000),
        chunks=int(resp.headers.get("X-Evren-Audio-Chunks") or 1),
        request_id=resp.headers.get("X-Evren-Request-Id"),
    )


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def _parse_capabilities(c: JSON | None) -> LLMModelCapabilities | None:
    if c is None:
        return None
    return LLMModelCapabilities(
        tools=c.get("tools"), thinking=c.get("thinking"), reasoning_effort=c.get("reasoning_effort"),
        reasoning_effort_values=c.get("reasoning_effort_values"),
        reasoning_effort_aliases=c.get("reasoning_effort_aliases"), vision=c.get("vision"),
        max_images_per_request=c.get("max_images_per_request"), response_format=c.get("response_format"),
        seed=c.get("seed"), top_k=c.get("top_k"), stop=c.get("stop"),
    )


def _parse_model(m: JSON) -> LLMModel:
    return LLMModel(
        id=str(m["id"]), task=str(m.get("task") or "chat"), modalities=list(m.get("modalities") or ["text"]),
        owned_by=str(m.get("owned_by") or "evren"), created=int(m.get("created") or 0), pricing=m.get("pricing"),
        context_length=m.get("context_length"), default_max_output_tokens=m.get("default_max_output_tokens"),
        capabilities=_parse_capabilities(m.get("capabilities")), precision=m.get("precision"),
    )


def parse_models(body: JSON) -> list[LLMModel]:
    return [_parse_model(m) for m in body.get("data") or []]


def parse_model(body: JSON) -> LLMModel:
    """`GET /v1/models/{model}` kaydı — tek bir modelin görev/modalite/fiyat/kapasite bilgisi."""
    return _parse_model(body)


def parse_decision(body: JSON, headers: httpx.Headers | None, requested_model: str) -> DecisionResult:
    return DecisionResult(
        answers=dict(body.get("answers") or {}), model=str(body.get("model") or requested_model),
        usage=dict(body.get("usage") or {}), id=body.get("id"), raw=body,
        meta=parse_meta(headers) if headers is not None else ResponseMeta(),
    )


def parse_decision_batch(body: JSON, headers: httpx.Headers, requested_model: str) -> DecisionBatchResult:
    items = [parse_decision(item, None, requested_model) for item in body.get("results") or []]
    return DecisionBatchResult(
        results=items, usage=dict(body.get("total_usage") or body.get("usage") or {}),
        id=body.get("id"), meta=parse_meta(headers),
    )


def parse_ocr(body: JSON, headers: httpx.Headers, requested_model: str) -> OcrResult:
    return OcrResult(text=str(body.get("text") or ""), model=str(body.get("model") or requested_model),
                     meta=parse_meta(headers))


def parse_transcription(resp: httpx.Response, response_format: str) -> Transcription:
    media_id = resp.headers.get("x-evren-media-id")
    if response_format in ("text", "srt"):
        return Transcription(text=resp.text, media_id=media_id, meta=parse_meta(resp.headers))
    body: JSON = resp.json()
    return Transcription(text=str(body.get("text") or ""), raw=body, media_id=media_id, meta=parse_meta(resp.headers))


def parse_quota(body: JSON) -> QuotaStatus:
    return QuotaStatus(
        level=str(body.get("level") or "unknown"),
        remaining_cr=float(body.get("remaining_cr") or 0), held_cr=float(body.get("held_cr") or 0),
        used_tokens=body.get("used_tokens"), cap=body.get("cap"), window_minutes=body.get("window_minutes"),
        reset_at=body.get("reset_at"), usage_ratio=_float(body.get("usage_ratio")),
        daily_used_tokens=body.get("daily_used_tokens"), daily_limit_tokens=body.get("daily_limit_tokens"),
        daily_remaining_tokens=body.get("daily_remaining_tokens"), daily_reset_at=body.get("daily_reset_at"),
        concurrency_limit=body.get("concurrency_limit"), concurrent_requests=body.get("concurrent_requests"),
        model=body.get("model"), model_concurrent_requests=body.get("model_concurrent_requests"),
        model_concurrency_limit=body.get("model_concurrency_limit"), fair_share_active=body.get("fair_share_active"),
    )


def parse_request_status(body: JSON) -> RequestStatus:
    return RequestStatus(
        request_id=str(body["request_id"]), execution_terminal=str(body.get("execution_terminal") or ""),
        charge_terminal=bool(body.get("charge_terminal")), is_billing_pending=bool(body.get("is_billing_pending")),
        state_version=int(body.get("state_version") or 0), collected_cr=_float(body.get("collected_cr")),
        outstanding_cr=_float(body.get("outstanding_cr")), collection_state=body.get("collection_state"),
    )


def _output_text(output: list[JSON]) -> str:
    parts = [
        str(part.get("text") or "")
        for item in output if item.get("type") == "message"
        for part in item.get("content") or [] if part.get("type") == "output_text"
    ]
    return "".join(parts)


def parse_response(body: JSON, headers: httpx.Headers, requested_model: str) -> ResponseResult:
    output = list(body.get("output") or [])
    return ResponseResult(
        id=body.get("id"), output_text=str(body.get("output_text") or _output_text(output)),
        model=str(body.get("model") or requested_model), output=output, usage=dict(body.get("usage") or {}),
        previous_response_id=body.get("previous_response_id"), raw=body, meta=parse_meta(headers),
    )


def parse_terms_status(body: JSON) -> TermsStatus:
    return TermsStatus(
        current_version=int(body.get("current_version") or 0), accepted=bool(body.get("accepted")),
        is_material=body.get("is_material"), doc_path=body.get("doc_path"),
    )


def parse_terms_acceptance(body: JSON) -> TermsAcceptance:
    return TermsAcceptance(
        accepted_version=int(body.get("accepted_version") or 0), accepted_at=body.get("accepted_at"),
    )


def moderation_body(input: str | list[str], model: str | None) -> JSON:
    body: JSON = {"input": input}
    if model:
        body["model"] = model
    return body


def _verdict(item: JSON) -> ModerationVerdict:
    return ModerationVerdict(
        flagged=bool(item.get("flagged")),
        categories={str(k): bool(v) for k, v in (item.get("categories") or {}).items()},
        scores={str(k): float(v) for k, v in (item.get("category_scores") or {}).items() if isinstance(v, (int, float))},
        evren=dict(item.get("evren") or {}),
    )


def parse_moderation(body: JSON, headers: httpx.Headers, requested_model: str) -> ModerationResult:
    return ModerationResult(
        model=str(body.get("model") or requested_model), results=[_verdict(r) for r in body.get("results") or []],
        id=body.get("id"), meta=parse_meta(headers),
    )


def input_items_params(limit: int | None, order: str | None, after: str | None) -> JSON | None:
    params = {k: v for k, v in (("limit", limit), ("order", order), ("after", after)) if v is not None}
    return params or None


def parse_input_items(body: JSON) -> ResponseInputItems:
    return ResponseInputItems(
        items=list(body.get("data") or []), first_id=body.get("first_id"),
        last_id=body.get("last_id"), has_more=bool(body.get("has_more")), raw=body,
    )


def input_tokens_body(model: str, input: Any, extra: JSON) -> JSON:
    return {**extra, "model": model, "input": input}


def parse_input_tokens(body: JSON) -> InputTokensResult:
    return InputTokensResult(input_tokens=int(body.get("input_tokens") or 0), raw=body)
