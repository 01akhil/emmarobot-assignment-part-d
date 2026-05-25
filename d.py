"""
d.py — Record scroll extractor (Gemini vision + pyautogui)

Runtime flow (matches main() → run_one_session → run_scroll_extraction_loop):

  main()
    → API key, dedupe prompt, user query
    → run_one_session()
         → reset_session_state()
         → run_scroll_extraction_loop()
         → save_session_results()

File layout (support code first, pipeline near bottom):
  CONFIG → logging → Gemini client → session → CLI → capture → intent types
  → record parsing → LLM filter → VLM 1 → geometry → scroll-stop helpers
  → Startup VLM → visual feedback → VLM 2 prompts/extract → RapidOCR → VLM 3
  → save/annotate → run_scroll_extraction_loop → run_one_session → main()

Single-file layout is intentional.
"""

import os
import platform
import sys
import time
import json
import re
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple, Union

import pyautogui
from PIL import Image, ImageDraw
from colorama import Fore, Style, init
from google import genai
from google.genai import types

init(autoreset=True)


VERBOSE_LOGS = False


# =============================================================================
# CONFIG
# =============================================================================

# --- Gemini ---
API_KEY = ""
MODEL_NAME = "gemini-3.1-flash-lite-preview"
MAX_REQUESTS_PER_MINUTE = 10 
VLM_RETRY_MAX_ATTEMPTS = 5  
VLM_RETRY_DELAY_SEC = 10
VLM2_TEMPERATURE = 0.0

# --- pyautogui scrolling (negative = scroll down; Mac uses smaller wheel units) ---
pyautogui.FAILSAFE = False
SCROLL_AMOUNT = -35 if platform.system() == "Darwin" else -300
SCROLL_DELAY = 2
CURSOR_TRACE_PAUSE = 0.35

# --- Table/spreadsheet: extract ALL visible rows each screen (not frame diff) ---
TABLE_USE_FULL_SCREEN_EXTRACT = True

# VLM 3 width/height; RapidOCR aligns top/bottom via row fingerprint in ±N row bands (CPU).
TABLE_USE_RAPID_OCR_REFINE = True
# False = trust VLM 3 boxes; OCR only refines Y when fingerprint scores high (no post-drop).
TABLE_OCR_STRICT_BOX_VERIFY = False
RAPID_OCR_ROW_WINDOW = 2
RAPID_OCR_MIN_MATCH_SCORE = 0.62
RAPID_OCR_MIN_CONFIDENCE = 0.35
RAPID_OCR_UPSCALE = 1.5

# Row criteria: LLM filter applies USER MESSAGE (+ startup JSON as hints). No code/regex filters.
PREFILTER_USE_LLM_ONLY = True

# Text-only LLM steps: batch payloads when large — never truncate tail candidate rows.
PREFILTER_CANDIDATES_MAX_BLOB_CHARS = 120_000
VLM2_CANDIDATES_MAX_BLOB_CHARS = 120_000

# Cross-scroll dedupe: remember rows saved on the last N screenshot steps (not whole session).
DEDUPE_LAST_N_SCREENS = 4

# --- Output paths (same folder as this script) ---
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANNOTATED_DIR = os.path.join(_SCRIPT_DIR, "annotated")
RESULTS_PATH = os.path.join(_SCRIPT_DIR, "results.json")


def _ensure_dir_for_file(filepath: str) -> None:
    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        os.makedirs(parent, exist_ok=True)


_ensure_dir_for_file(os.path.join(ANNOTATED_DIR, "_.png"))

CLIENT: Optional[genai.Client] = None

ContentPart = Union[str, Image.Image]

_request_timestamps: List[float] = []


# =============================================================================
# Logging & terminal UX
# =============================================================================


def _stderr_tty() -> bool:
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def format_clickable_path(path: str) -> str:
    """OSC 8 hyperlink for terminals that support opening files/folders."""
    abs_p = os.path.abspath(path)
    if not _stderr_tty():
        return abs_p
    try:
        uri = Path(abs_p).as_uri()
    except ValueError:
        return abs_p
    return f"\033]8;;{uri}\033\\{abs_p}\033]8;;\033\\"


def log_event(role: str, message: str) -> None:
    """Colored customer-facing log line (stderr), same roles as main.py."""
    roles = {
        "SYS": f"{Fore.YELLOW}[SYSTEM]{Style.RESET_ALL}",
        "VLM": f"{Fore.MAGENTA}[VLM]{Style.RESET_ALL}",
        "ACT": f"{Fore.GREEN}[ACTION]{Style.RESET_ALL}",
        "USER": f"{Fore.BLUE}[USER]{Style.RESET_ALL}",
        "OUT": f"{Fore.GREEN}[OUTPUT]{Style.RESET_ALL}",
    }
    print(f"{roles.get(role, f'[{role}]')} {message}", file=sys.stderr, flush=True)


def log_debug(message: str) -> None:
    if VERBOSE_LOGS:
        log_event("SYS", message)


def log_verbose(role: str, message: str) -> None:
    """Developer-only lines (OCR fingerprints, etc.) when VERBOSE_LOGS is True."""
    if VERBOSE_LOGS:
        log_event(role, message)


def log_progress(message: str) -> None:
    """One-line stage updates when VERBOSE_LOGS is off (finished-product console)."""
    if not VERBOSE_LOGS:
        log_event("SYS", message)


# =============================================================================
# Gemini client — API key, rolling rate limit, generate_content + JSON retries
# =============================================================================


def ensure_gemini_configured() -> bool:
    """Prompt for API key if missing; create google.genai Client. Returns False to exit."""
    global API_KEY, CLIENT
    if CLIENT is not None:
        return True

    resolved = (API_KEY or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved:
        print(
            f"\n{Fore.YELLOW}{Style.BRIGHT}Gemini API key is not set.{Style.RESET_ALL}\n"
            "Enter your key below, or set GEMINI_API_KEY in the environment, then run again.\n",
            file=sys.stderr,
        )
        resolved = input(
            f"{Fore.BLUE}API key (paste here, or Enter to exit): {Style.RESET_ALL}"
        ).strip()

    if not resolved:
        print(
            f"\n{Fore.YELLOW}No API key provided — exiting.{Style.RESET_ALL}\n",
            file=sys.stderr,
        )
        return False

    API_KEY = resolved
    try:
        CLIENT = genai.Client(api_key=resolved)
    except Exception as e:
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        print(
            f"\n{Fore.YELLOW}Could not initialize Gemini:{Style.RESET_ALL} {msg[:300]}\n",
            file=sys.stderr,
        )
        return False

    return True


def friendly_api_error(exc: BaseException) -> str:
    """Short customer-facing message for Gemini API failures."""
    text = str(exc).upper()
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "API rate limit reached — wait a minute and try again."
    if "503" in text or "UNAVAILABLE" in text:
        return "Gemini service temporarily unavailable — try again shortly."
    if "401" in text or "UNAUTHENTICATED" in text:
        return "Invalid API key — check your key and try again."
    if "403" in text or "PERMISSION_DENIED" in text:
        return "API permission denied — check project access and billing."
    short = str(exc).strip().splitlines()[0]
    return f"API error: {short[:200]}"


def wait_for_rate_limit() -> None:
    """Block until another API call is allowed (max MAX_REQUESTS_PER_MINUTE per 60s)."""
    global _request_timestamps
    while True:
        now = time.time()
        _request_timestamps = [t for t in _request_timestamps if now - t < 60]
        if len(_request_timestamps) < MAX_REQUESTS_PER_MINUTE:
            return
        oldest = min(_request_timestamps)
        sleep_s = 60 - (now - oldest) + 0.05
        log_event(
            "SYS",
            f"Rate limit — waiting {sleep_s:.0f}s "
            f"({len(_request_timestamps)}/{MAX_REQUESTS_PER_MINUTE} requests per minute).",
        )
        time.sleep(max(sleep_s, 0.1))


def _normalize_contents(args: tuple) -> List[ContentPart]:
    """Accept generate_content_rl([prompt, img]) or generate_content_rl(prompt, img)."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return list(args[0])
    return list(args)


_VLM2_EXTRACT_GENERATION_CONFIG = types.GenerateContentConfig(
    temperature=0.0,
    response_mime_type="application/json",
)
_VLM3_BBOX_GENERATION_CONFIG = types.GenerateContentConfig(
    temperature=VLM2_TEMPERATURE,
    response_mime_type="application/json",
)


def generate_content_rl(*args, **kwargs) -> Any:
    """Rate-limited wrapper; retries on API errors (same call, no scroll)."""
    vlm_label = kwargs.pop("vlm_label", "VLM")
    config = kwargs.pop("config", None)
    if kwargs:
        log_debug(f"Ignoring unsupported kwargs: {list(kwargs.keys())}")
    if CLIENT is None:
        raise RuntimeError("Gemini client not initialized — call ensure_gemini_configured() first.")
    contents = _normalize_contents(args)
    gen_kwargs: Dict[str, Any] = {"model": MODEL_NAME, "contents": contents}
    if config is not None:
        gen_kwargs["config"] = config

    for attempt in range(1, VLM_RETRY_MAX_ATTEMPTS + 1):
        wait_for_rate_limit()
        _request_timestamps.append(time.time())
        try:
            return CLIENT.models.generate_content(**gen_kwargs)
        except Exception as e:
            log_event("SYS", friendly_api_error(e))
            if attempt >= VLM_RETRY_MAX_ATTEMPTS:
                return None
            log_event(
                "SYS",
                f"{vlm_label}: service error — retry {attempt}/{VLM_RETRY_MAX_ATTEMPTS} "
                "(same image, no scroll)…",
            )
            time.sleep(VLM_RETRY_DELAY_SEC)
    return None


def request_vlm_json(
    label: str,
    contents: List[ContentPart],
    parse_fn: Callable[[str], Any],
    *,
    failure_returns: Any = None,
    config: Optional[types.GenerateContentConfig] = None,
) -> Any:
    """
    Call Gemini, parse JSON via parse_fn(raw). Retries on unavailable API, empty text, or parse errors.
    Returns failure_returns only after all attempts fail (caller should not scroll).
    """
    last_raw = ""
    for attempt in range(1, VLM_RETRY_MAX_ATTEMPTS + 1):
        response = generate_content_rl(contents, vlm_label=label, config=config)
        if response is None:
            if attempt >= VLM_RETRY_MAX_ATTEMPTS:
                break
            log_debug(
                f"{label}: unavailable — retry {attempt}/{VLM_RETRY_MAX_ATTEMPTS} "
                "(same image, no scroll)…",
            )
            time.sleep(VLM_RETRY_DELAY_SEC)
            continue

        raw = safe_response_text(response)
        last_raw = raw
        if not raw.strip():
            if attempt >= VLM_RETRY_MAX_ATTEMPTS:
                break
            log_debug(
                f"{label}: empty response — retry {attempt}/{VLM_RETRY_MAX_ATTEMPTS} "
                "(same image, no scroll)…",
            )
            time.sleep(VLM_RETRY_DELAY_SEC)
            continue

        try:
            parsed = parse_fn(raw)
            log_vlm_output(label, raw, parsed)
            return parsed
        except Exception as e:
            if attempt >= VLM_RETRY_MAX_ATTEMPTS:
                break
            log_debug(
                f"{label}: invalid response — retry {attempt}/{VLM_RETRY_MAX_ATTEMPTS} "
                "(same image, no scroll)…",
            )
            log_debug(str(e)[:300])
            if last_raw:
                log_debug(last_raw[:600])
            time.sleep(VLM_RETRY_DELAY_SEC)

    if VERBOSE_LOGS:
        log_event(
            "SYS",
            f"{label}: failed after {VLM_RETRY_MAX_ATTEMPTS} attempts (same image).",
        )
    else:
        log_event("SYS", "Screen analysis failed on this view — retrying…")
    if last_raw:
        log_debug(last_raw[:800])
    return failure_returns


def safe_response_text(response) -> str:
    """Read model text without raising error when candidates are empty or content is blocked."""
    if response is None:
        return ""

    try:
        text = (response.text or "").strip()
        if text:
            return text
    except ValueError as e:
        log_debug(f"response.text unavailable: {e}")

    fb = getattr(response, "prompt_feedback", None)
    br = getattr(fb, "block_reason", None) if fb else None
    if br:
        msg = getattr(fb, "block_reason_message", "") or ""
        log_event("SYS", f"Request blocked by safety filter ({br}).")
        log_debug(msg.strip() or "(no details)")
        return ""

    try:
        cands = list(response.candidates or [])
    except (AttributeError, TypeError, ValueError):
        cands = []

    if not cands:
        log_event("SYS", "No response from the model — retrying next step may help.")
        log_debug(f"prompt_feedback={fb!r}")
        return ""

    chunks: List[str] = []
    for c in cands:
        content = getattr(c, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", None) or ():
            t = getattr(part, "text", None)
            if t:
                chunks.append(t)

    text = "".join(chunks).strip()
    if text:
        return text

    fr = getattr(cands[0], "finish_reason", None)
    log_event("SYS", "Empty model response.")
    log_debug(f"finish_reason={fr!r}")
    return ""


def log_vlm_output(label: str, raw_text: str, parsed: Optional[object] = None) -> None:
    """Developer-only: full VLM raw/parsed output when VERBOSE_LOGS is True."""
    if not VERBOSE_LOGS:
        return
    border = "-" * 56
    print(f"\n{border}", file=sys.stderr)
    print(f"  {label} — raw response", file=sys.stderr)
    print(border, file=sys.stderr)
    print(raw_text or "(empty)", file=sys.stderr)
    if parsed is not None:
        print(f"\n  {label} — parsed", file=sys.stderr)
        print(border, file=sys.stderr)
        try:
            print(json.dumps(parsed, ensure_ascii=False, indent=2), file=sys.stderr)
        except (TypeError, ValueError):
            print(parsed, file=sys.stderr)
    print(border, file=sys.stderr)


# =============================================================================
# Session state (reset at the start of each user query via reset_session_state)
# =============================================================================

user_message: str = ""

user_filter: str = ""
target_count: Optional[int] = None
required_match_value: Optional[str] = None
required_match_column: Optional[str] = None
content_is_table: bool = False
prefilter_rule: Optional[Dict] = None
# VLM 3 box size: "field_only" | "full_record" | None (infer from message in VLM 3)
box_target_scope: Optional[str] = None
box_target_attribute: Optional[str] = None

all_records: List[Dict] = []
# Rolling memory: fingerprints/ids saved on the last DEDUPE_LAST_N_SCREENS steps that saved rows.
recent_screen_dedupe: deque = deque(maxlen=DEDUPE_LAST_N_SCREENS)
dedupe_across_scrolls: bool = True

last_screenshot: Optional[Image.Image] = None
last_scroll_focus_logical: Optional[Tuple[float, float]] = None

iteration = 0
annotation_run_id: str = ""
consecutive_identical_frames = 0
empty_document_streak = 0
scroll_end_streak = 0
STOP_IDENTICAL_ITERATIONS = 2
STOP_EMPTY_DOCUMENT_ITERATIONS = 2
STOP_SCROLL_END_ITERATIONS = 2


# =============================================================================
# CLI prompts (interactive driver uses these; entrypoint at bottom of file)
# =============================================================================


def _new_annotation_run_id() -> str:
    """Unique folder-safe id for one search run (timestamp + milliseconds)."""
    t = time.localtime()
    ms = int((time.time() % 1) * 1000)
    return time.strftime("%Y%m%d_%H%M%S", t) + f"_{ms:03d}"


def annotated_image_path(iteration_label: int) -> str:
    """Path for an annotated PNG; unique per run and scroll step."""
    tag = annotation_run_id or _new_annotation_run_id()
    return os.path.join(ANNOTATED_DIR, f"annotated_{tag}_{iteration_label}.png")


def reset_session_state() -> None:
    """Clear per-run extraction state before a new user query."""
    global user_filter, target_count, required_match_value, required_match_column
    global content_is_table, prefilter_rule, box_target_scope, box_target_attribute
    global all_records, recent_screen_dedupe
    global last_screenshot, last_scroll_focus_logical
    global iteration, annotation_run_id, consecutive_identical_frames, empty_document_streak, scroll_end_streak

    user_filter = ""
    target_count = None
    required_match_value = None
    required_match_column = None
    content_is_table = False
    prefilter_rule = None
    box_target_scope = None
    box_target_attribute = None
    all_records = []
    recent_screen_dedupe = deque(maxlen=DEDUPE_LAST_N_SCREENS)
    last_screenshot = None
    last_scroll_focus_logical = None
    iteration = 0
    annotation_run_id = _new_annotation_run_id()
    consecutive_identical_frames = 0
    empty_document_streak = 0
    scroll_end_streak = 0


def _union_recent_dedupe_fingerprints() -> Set[str]:
    """Fingerprints from rows saved on the last DEDUPE_LAST_N_SCREENS steps."""
    out: Set[str] = set()
    for snap in recent_screen_dedupe:
        out |= snap.get("fingerprints", set())
    return out


def _union_recent_dedupe_row_ids() -> Set[str]:
    """Stable row ids from rows saved on the last DEDUPE_LAST_N_SCREENS steps."""
    out: Set[str] = set()
    for snap in recent_screen_dedupe:
        out |= snap.get("row_ids", set())
    return out


def ask_skip_already_processed() -> bool:
    """True = skip rows saved on any of the last DEDUPE_LAST_N_SCREENS steps. False = no skip."""
    while True:
        ans = input(
            f"\n{Fore.BLUE}Skip rows already saved on the last {DEDUPE_LAST_N_SCREENS} "
            f"screens (not the whole session)? (y/n): {Style.RESET_ALL}"
        ).strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        log_event("SYS", "Please enter y or n.")


def prompt_user_query() -> str:
    return input(
        f"\n{Fore.BLUE}What do you want? "
        f"(e.g. get 8 records where description is coffee){Style.RESET_ALL}\n> "
    ).strip()


def print_script_intro() -> None:
    """Brief feature overview shown once before API key setup."""
    print(
        f"\n{Fore.CYAN}{Style.BRIGHT}About this tool{Style.RESET_ALL}\n"
        "This is a VLM-based script that understands the screen, moves the mouse around "
        "the desired information as a real human would, and saves annotated screenshots "
        "along with a JSON file containing the extracted information.\n\n"
        "It also includes a deduplication mechanism that prevents processing information "
        "already captured in previous screenshots or scrolls, similar to how a human "
        "naturally avoids rereading the same content.\n\n"
        "Before starting each search, keep the target window open and position this terminal "
        "to the side, top, or any area where it does not cover the target window, while still "
        "allowing you to view the results in the terminal.\n",
        file=sys.stderr,
    )


def ask_use_again() -> bool:
    while True:
        ans = input(
            f"\n{Fore.BLUE}Do you want to run another search? (y/n): {Style.RESET_ALL}"
        ).strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        log_event("SYS", "Please enter y or n.")


# =============================================================================
# Screen capture
# =============================================================================


def capture_screen() -> Image.Image:
    return pyautogui.screenshot().convert("RGB")


# =============================================================================
# Parsed user intent (Startup VLM / text LLM — no regex, no hardcoded columns)
# =============================================================================


class ParsedUserIntent(NamedTuple):
    user_filter: str
    target_count: Optional[int]
    scroll_focus: Optional[Tuple[float, float]]
    filter_match_value: Optional[str]
    filter_match_column: Optional[str]
    content_is_table: bool
    filter_rule: Optional[Dict]
    box_target_scope: Optional[str]
    box_target_attribute: Optional[str]


def _coerce_optional_positive_int(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    try:
        n = int(raw)
        return n if n >= 1 else None
    except (TypeError, ValueError):
        return None


def _coerce_optional_str(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _coerce_bool(raw: Any) -> bool:
    if raw is True:
        return True
    if raw is False or raw is None:
        return False
    if isinstance(raw, (int, float)):
        return bool(raw)
    return str(raw).strip().lower() in ("true", "yes", "1", "on")


def _coerce_filter_rule(raw: Any) -> Optional[Dict]:
    """Structured filter from startup (comparison, semantic, literal, compound)."""
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("type", "")).strip().lower()
    if kind in ("", "none", "null"):
        return None
    rule: Dict = {"type": kind}
    col = _coerce_optional_str(raw.get("column"))
    op = _coerce_optional_str(raw.get("operator"))
    val = raw.get("value")
    if val is not None and str(val).strip():
        rule["value"] = str(val).strip()
    if col:
        rule["column"] = col
    if op:
        rule["operator"] = op.strip()
    desc = _coerce_optional_str(raw.get("description"))
    if desc:
        rule["description"] = desc
    if kind == "compound":
        subs = raw.get("conditions") or raw.get("rules")
        if isinstance(subs, list):
            coerced: List[Dict] = []
            for sub in subs:
                if not isinstance(sub, dict):
                    continue
                c = _coerce_filter_rule(sub)
                if c:
                    coerced.append(c)
            if coerced:
                rule["conditions"] = coerced
    if kind == "one_of":
        vals = raw.get("values") or raw.get("value")
        if isinstance(vals, list):
            rule["values"] = [str(v).strip() for v in vals if str(v).strip()]
        elif vals is not None and str(vals).strip():
            rule["values"] = [str(vals).strip()]
    return rule


def _coerce_box_target_scope(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("field_only", "field", "single_field", "attribute_only", "partial"):
        return "field_only"
    if s in ("full_record", "full", "record", "row", "card", "entry", "whole"):
        return "full_record"
    return None


_TEXT_SEARCH_COLUMN_KEYS = frozenset(
    {
        "description",
        "desc",
        "name",
        "title",
        "item",
        "product",
        "label",
        "text",
        "summary",
        "notes",
        "comment",
    }
)


def _column_is_fuzzy_text_search(column: Optional[str]) -> bool:
    key = _normalize_match_key(column or "")
    if not key:
        return False
    if key in _TEXT_SEARCH_COLUMN_KEYS:
        return True
    return any(tok in key for tok in ("desc", "name", "title", "item", "product"))


def _sanitize_startup_intent(intent: ParsedUserIntent) -> ParsedUserIntent:
    """
    Startup VLM often echoes user typos into filter_match_* — clear for text columns
    and force semantic filter_rule (no regex; column-kind heuristic only).
    """
    col = (intent.filter_match_column or "").strip()
    rule = intent.filter_rule
    kind = str(rule.get("type", "")).lower() if isinstance(rule, dict) else ""

    use_semantic_only = (
        kind in ("semantic", "compound")
        or _column_is_fuzzy_text_search(col)
        or (intent.filter_match_value and not col)
    )

    if not use_semantic_only:
        return intent

    col_label = col or "the relevant text column"
    semantic_desc = (
        f"rows where {col_label} matches what the user meant in their message "
        f"(use on-screen cell text; ignore spelling typos in the typed query)"
    )
    if isinstance(rule, dict) and kind == "semantic":
        desc = (rule.get("description") or "").strip()
        if desc and "typo" not in desc.lower():
            semantic_desc = desc
        new_rule: Optional[Dict] = {**rule, "type": "semantic", "description": semantic_desc}
    else:
        new_rule = {"type": "semantic", "description": semantic_desc}

    uf = intent.user_filter
    typo_val = (intent.filter_match_value or "").strip()
    if typo_val and typo_val.lower() in uf.lower():
        uf = (
            f"get all records where {col_label} matches the text the user meant "
            f"(from on-screen values; not the literal typed spelling «{typo_val}»)"
        )

    return ParsedUserIntent(
        user_filter=uf,
        target_count=intent.target_count,
        scroll_focus=intent.scroll_focus,
        filter_match_value=None,
        filter_match_column=None,
        content_is_table=intent.content_is_table,
        filter_rule=new_rule,
        box_target_scope=intent.box_target_scope,
        box_target_attribute=intent.box_target_attribute,
    )


def _parse_startup_intent_json(
    text: str,
    *,
    screenshot: Optional[Image.Image],
    raw: str,
) -> ParsedUserIntent:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")

    filt = (data.get("user_filter") or raw).strip()
    focus = scroll_focus_json_to_logical(screenshot, data) if screenshot is not None else None

    intent = ParsedUserIntent(
        user_filter=filt,
        target_count=_coerce_optional_positive_int(data.get("target_count")),
        scroll_focus=focus,
        filter_match_value=_coerce_optional_str(data.get("filter_match_value")),
        filter_match_column=_coerce_optional_str(data.get("filter_match_column")),
        content_is_table=_coerce_bool(data.get("content_is_table")),
        filter_rule=_coerce_filter_rule(data.get("filter_rule")),
        box_target_scope=_coerce_box_target_scope(data.get("box_target_scope")),
        box_target_attribute=_coerce_optional_str(data.get("box_target_attribute")),
    )
    return _sanitize_startup_intent(intent)


def apply_parsed_user_intent(intent: ParsedUserIntent) -> None:
    """Set session globals from Startup VLM / text LLM (no regex)."""
    global user_filter, target_count, required_match_value, required_match_column
    global content_is_table, prefilter_rule, box_target_scope, box_target_attribute
    global last_scroll_focus_logical

    user_filter = intent.user_filter.strip() or user_message.strip()
    target_count = intent.target_count
    required_match_value = intent.filter_match_value
    required_match_column = intent.filter_match_column
    content_is_table = intent.content_is_table
    prefilter_rule = intent.filter_rule
    box_target_scope = intent.box_target_scope
    box_target_attribute = intent.box_target_attribute
    if intent.scroll_focus is not None:
        last_scroll_focus_logical = intent.scroll_focus

    if _is_context_extraction_query():
        required_match_value = None
        required_match_column = None
    elif prefilter_rule and str(prefilter_rule.get("type", "")).lower() in (
        "semantic",
        "compound",
    ):
        required_match_value = None
        required_match_column = None


def _minimal_intent_from_message(raw: str) -> ParsedUserIntent:
    msg = (raw or "").strip()
    return ParsedUserIntent(
        user_filter=msg,
        target_count=None,
        scroll_focus=None,
        filter_match_value=None,
        filter_match_column=None,
        content_is_table=False,
        filter_rule=None,
        box_target_scope=None,
        box_target_attribute=None,
    )


def merge_parsed_intents(
    primary: Optional[ParsedUserIntent],
    supplement: Optional[ParsedUserIntent],
    raw: str,
) -> ParsedUserIntent:
    base = primary or supplement or _minimal_intent_from_message(raw)
    if not supplement:
        return base
    sup = supplement
    filt = (base.user_filter or sup.user_filter or raw).strip()
    return ParsedUserIntent(
        user_filter=filt,
        target_count=(
            base.target_count if base.target_count is not None else sup.target_count
        ),
        scroll_focus=base.scroll_focus or sup.scroll_focus,
        filter_match_value=base.filter_match_value or sup.filter_match_value,
        filter_match_column=base.filter_match_column or sup.filter_match_column,
        content_is_table=(
            base.content_is_table
            if base.scroll_focus is not None
            else (base.content_is_table or sup.content_is_table)
        ),
        filter_rule=base.filter_rule or sup.filter_rule,
        box_target_scope=base.box_target_scope or sup.box_target_scope,
        box_target_attribute=base.box_target_attribute or sup.box_target_attribute,
    )


_STARTUP_INTENT_JSON_FIELDS = """
Return STRICT JSON only:
{{
  "user_filter": "...",
  "target_count": null,
  "filter_match_value": null,
  "filter_match_column": null,
  "filter_rule": null,
  "content_is_table": false,
  "box_target_scope": null,
  "box_target_attribute": null,
  "scroll_focus_2d": [y, x]
}}

Infer everything from the user message AND what you see on screen (column headers, control labels, layout).
Do NOT assume fixed column names — use on-screen header text for filter_match_column / filter_rule.column.

Field rules:
- user_filter: natural-language criteria for WHICH records match (not how many). MUST use typo-corrected wording from the screenshot (e.g. user typed coffeeee, cells show Coffee → write "coffee" / "Coffee", not coffeeee).
- target_count: positive integer cap, or null if unlimited.
- filter_match_value / filter_match_column: ONLY for exact codes (ID, SKU, email, status enum, ticket number) — NOT for Description/Name/Title/Item/product text.
  For "description is coffee", "name contains X", product text: set filter_match_value AND filter_match_column to null; use filter_rule type "semantic" only.
  NEVER use for playlist/page/context extraction — keep filter_match_* null.
- filter_rule: HINTS for the LLM filter (not executed as Python code). Parse the full user message into JSON the LLM can use. null if none.
  Prefer type "semantic" with a clear description when logic is complex; or "compound" listing each criterion:
  {{"type": "compound", "conditions": [
    {{"type": "literal", "column": "Item", "value": "pencil"}},
    {{"type": "comparison", "column": "Units", "operator": ">", "value": "50"}}
  ]}}
  For OR on one column: {{"type": "one_of", "column": "Item", "values": ["pencil", "binder"]}}
  For OR/NOT/BETWEEN across rules: {{"type": "semantic", "description": "full user criteria in one sentence"}}
  The LLM filter always reads the raw USER MESSAGE first; this field supplements it.
  TYPO / INTENT: Read actual cell values on the screenshot. If the user typed a misspelling (coffeeee, coffe), correct user_filter to what they meant (e.g. "coffee") using on-screen text (e.g. "Coffee"). Never put the typo in filter_match_value or inside quotes in filter_rule.description.
- content_is_table: see CONTENT_IS_TABLE rules below (layout-based only — never hardcode an app name).
- box_target_scope: how VLM 3 should SIZE boxes (not which rows to keep). Infer from user wording — never hardcode a site or brand.
  - "field_only": user wants a specific attribute only (one column, names, titles, prices, IDs, emails, URLs, ratings, dates as the deliverable). Example pattern: "get [count] [attribute] of …" / "list the names" / "only the title".
  - "full_record": user wants whole records/rows/cards/entries/data/items (entire unit). Example pattern: "get N records" / "rows where" / "each entry" / "all data".
  - null: unclear — VLM 3 will infer from USER MESSAGE.
- box_target_attribute: when box_target_scope is field_only, the human label of that attribute from the message or on-screen header (e.g. Name, Title, Channel, Price) — null if unknown.
- scroll_focus_2d: normalized 0-1000 [y, x] center of PRIMARY scrollable pane; use [500,500] for text-only fallback.
"""

_CONTENT_IS_TABLE_STARTUP_GUIDANCE = """
CONTENT_IS_TABLE — decide from SCREEN LAYOUT only (never hardcode app/website names):

Set content_is_table TRUE only when the PRIMARY pane is a SPREADSHEET / DATA GRID DOCUMENT:
- Visible cell grid used for data entry or analysis (Excel, Google Sheets, Airtable grid, CSV viewers, database tables).
- Column letters (A,B,C) and/or row numbers (1,2,3) on edges, formula bar, or clear rectangular CELL matrix as the main focus.
- Cells are the unit of data; rows are uniform data records in a workbook-style grid.

Set content_is_table FALSE when the PRIMARY pane is an APPLICATION UI (even if it shows rows/columns):
- Media/streaming: playlists, songs, albums, artists, episode lists (often with cover art, duration, play controls).
- Feeds: cards, posts, comments, notifications, chat threads, timelines.
- E-commerce / social: product cards, profiles, thumbnails, mixed text+icons per row.
- Navigation sidebars, library lists, settings lists, wizards, dashboards with widgets.
- "Table-looking" lists (#, Title, Artist columns) inside an app are LIST UI — NOT spreadsheets.

When unsure: FALSE unless you clearly see a spreadsheet/workbook cell grid as the main document.
"""

_PREFILTER_CONTEXT_STARTUP_GUIDANCE = """
ROW FILTER vs CONTEXT (critical for LLM filter):

ROW FILTER — LLM filter applies criteria (not Python). Provide helpful filter_rule / filter_match_* hints:
- Text/description/name/item searches: filter_match_* null + filter_rule semantic (no literal typo in description).
- Exact code/status equality only: filter_match_column + filter_match_value.
- Multiple AND criteria: filter_rule type "compound" with one sub-rule per criterion.
- OR on one column: "one_of" with values array.
- Complex OR/NOT/dates: filter_rule type "semantic" with full description.
- user_filter: restate the user's criteria in clear language for the LLM filter.

CONTEXT EXTRACTION — use user_filter + filter_rule type "semantic" (keep filter_match_* null):
- User wants all items currently shown inside an open container (playlist, folder, page, feed pane).
- Patterns: "all songs/tracks/items/records from this playlist/page/view", "get everything in X", "from playlist X" while X is already open on screen.
- The container name (playlist title in header) is CONTEXT, not a per-row column. Song rows have Title/Artist, not Playlist=Name on each line.
- user_filter example: "all songs visible in the open playlist view matching Debuli-2"
- filter_rule example: {{"type": "semantic", "description": "song/track rows in the main list area of the open playlist view"}}
"""

_NON_TABLE_RECORD_TYPES = frozenset({
    "card",
    "list_item",
    "listitem",
    "playlist",
    "library_item",
    "song",
    "track",
    "album",
    "artist",
    "comment",
    "post",
    "feed_item",
    "product_card",
    "headline",
    "nav_item",
    "sidebar_item",
    "message",
    "thread",
    "notification",
    "profile",
    "media_item",
    "episode",
    "video",
    "channel",
})

_TABLE_RECORD_TYPES = frozenset({
    "table_row",
    "spreadsheet_row",
    "grid_row",
    "data_row",
    "sheet_row",
})


# =============================================================================
# LLM filter — row filter (literal equality fast path + LLM for comparisons / arbitrary queries)
# =============================================================================


def _normalize_match_key(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _field_value_for_column(fields: Dict[str, str], column: str) -> Optional[str]:
    if not fields or not column:
        return None
    want = _normalize_match_key(column)
    if not want:
        return None
    for k, v in fields.items():
        nk = _normalize_match_key(str(k))
        if nk == want or want in nk or nk in want:
            return str(v).strip()
    return None


def _normalize_match_value(value: str) -> str:
    """Fold punctuation/spacing for literal compare (Debuli-2 vs debuli 2)."""
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _is_context_extraction_query() -> bool:
    """User wants items from an already-open view, not rows where a cell equals a label."""
    text = f"{user_message} {user_filter}".lower()
    indicators = (
        "from this",
        "from that",
        "from the playlist",
        "from playlist",
        "from this playlist",
        "in this playlist",
        "in the playlist",
        "on this page",
        "in this view",
        "current view",
        "currently open",
        "this page",
        "all songs",
        "all song",
        "all tracks",
        "all track",
        "every song",
        "every track",
        "all items in",
        "all entries in",
        "get all from",
        "extract all from",
        "in this list",
        "from this list",
    )
    return any(p in text for p in indicators)


def _user_query_text() -> str:
    return f"{user_message} {user_filter}".strip()


def _query_needs_prefilter() -> bool:
    """Whether rows should be narrowed by LLM filter (any real search criteria)."""
    if prefilter_rule:
        return True
    if required_match_value and required_match_column:
        return True
    if _is_context_extraction_query():
        return True
    msg = _user_query_text()
    if not msg:
        return False
    lower = msg.lower()
    for phrase in (
        "all visible records",
        "all records on screen",
        "no topic filter",
        "no filter",
    ):
        if phrase in lower and "where" not in lower:
            return False
    return True


def _prefilter_criteria_summary(records: Optional[List[Dict]] = None) -> str:
    """Criteria for LLM filter — Startup-corrected user_filter is authoritative (text only)."""
    parts: List[str] = []
    um = user_message.strip()
    uf = user_filter.strip()
    if uf:
        parts.append(
            "SEARCH CRITERIA (authoritative — typo-corrected at startup from screenshot + message):\n"
            + uf
        )
    elif um:
        parts.append("SEARCH CRITERIA (authoritative):\n" + um)
    if um and uf and um != uf:
        parts.append(
            "Raw typed message (context only — if spelling differs from SEARCH CRITERIA, follow SEARCH CRITERIA):\n"
            + um
        )
    if prefilter_rule:
        parts.append(
            "Startup filter_rule hints (supplement SEARCH CRITERIA; never override OR/AND/NOT):\n"
            + json.dumps(prefilter_rule, ensure_ascii=False, indent=2)
        )
    if required_match_column and required_match_value:
        parts.append(
            f"Startup hint — column «{required_match_column}» equals «{required_match_value}»"
        )
    if _is_context_extraction_query():
        parts.append(
            "CONTEXT EXTRACTION: Keep song/track/list rows in the MAIN scrollable list. "
            "The open container title is context — not a per-row column. "
            "Exclude sidebar library entries unless the user asked for playlists."
        )
    return "\n\n".join(parts) if parts else um or uf or "(no criteria)"


def _parse_llm_prefilter_indices(text: str, n: int) -> List[int]:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    raw = data.get("matching_indices")
    if raw is None:
        raw = data.get("indices")
    if not isinstance(raw, list):
        raise ValueError("matching_indices must be a list")
    return [int(x) for x in raw if isinstance(x, int) and 0 <= x < n]


def _serialized_json_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False))


def _chunk_records_by_json_builder(
    records: List[Dict],
    build_payload: Callable[[List[Dict]], Any],
    max_blob_chars: int,
) -> List[List[Dict]]:
    """
    Split records into consecutive batches so each batch's JSON payload fits max_blob_chars.
    Unlike string truncation, every row is included in exactly one batch.
    """
    if not records:
        return []
    if _serialized_json_size(build_payload(records)) <= max_blob_chars:
        return [records]

    batches: List[List[Dict]] = []
    current: List[Dict] = []
    for rec in records:
        trial = current + [rec]
        if current and _serialized_json_size(build_payload(trial)) > max_blob_chars:
            batches.append(current)
            current = [rec]
        else:
            current = trial
    if current:
        batches.append(current)
    return batches


def _build_prefilter_compact(records: List[Dict]) -> List[Dict]:
    compact: List[Dict] = []
    for i, r in enumerate(records):
        entry: Dict = {"index": i, "text": r.get("text", "")}
        fields = r.get("fields")
        if isinstance(fields, dict) and fields:
            entry["fields"] = fields
        compact.append(entry)
    return compact


def _llm_prefilter_records_batch(
    records: List[Dict],
    criteria: str,
    *,
    batch_label: str,
) -> Optional[List[Dict]]:
    """One LLM filter call; indices are 0..len(records)-1 within this batch."""
    blob = json.dumps(_build_prefilter_compact(records), ensure_ascii=False)

    prompt = f"""
You are the LLM filter — extracted rows for a vision scraping tool. You are the ONLY filter — no regex, no screenshot (text only).

Startup VLM already read the user's screen and set SEARCH CRITERIA below (typos corrected there). Follow SEARCH CRITERIA, not raw typos in the optional raw typed message.

{criteria}

RULES:
1) Apply EVERY criterion in SEARCH CRITERIA: AND by default; OR only where the user says or/either; respect NOT/except/unless/between.
2) Use only columns present in each row's `fields`. Match column names flexibly (e.g. Item vs item).
3) Numeric comparisons: use the correct column. Parse numbers with or without commas.
4) Dates: compare using the same format as the cell.
5) Text matching — allow minor spelling/OCR differences between SEARCH CRITERIA and row cells when clearly the same word (coffee / Coffee / coffeee). Do not reject over one letter unless exact spelling was required.
6) CONTEXT: open playlist/page/view — keep main-list rows; playlist name is not a per-row column.
7) Exclude rows missing a column needed for a criterion.
8) Do not invent values or columns.

CANDIDATES (index → row):
{blob}

Return STRICT JSON only:
{{"matching_indices": [0, 2], "reasoning": "one short sentence listing criteria applied"}}
"""

    def _parse(raw: str) -> List[Dict]:
        indices = _parse_llm_prefilter_indices(raw, len(records))
        return [records[i] for i in indices]

    return request_vlm_json(
        batch_label,
        [prompt],
        _parse,
        failure_returns=None,
    )


def llm_prefilter_records(records: List[Dict]) -> Optional[List[Dict]]:
    """
    LLM filter (Gemini text only): filter rows by criteria.
    Typos are handled here via prompt; Startup VLM already corrected intent using the screenshot.
    """
    if not records:
        return []

    criteria = _prefilter_criteria_summary(records)
    batches = _chunk_records_by_json_builder(
        records,
        _build_prefilter_compact,
        PREFILTER_CANDIDATES_MAX_BLOB_CHARS,
    )
    if len(batches) > 1:
        log_debug(
            f"LLM filter: {len(records)} row(s) in {len(batches)} batch(es) "
            f"(max {PREFILTER_CANDIDATES_MAX_BLOB_CHARS} chars each, no truncation).",
        )

    all_kept: List[Dict] = []
    for batch_idx, batch_records in enumerate(batches):
        label = (
            "LLM filter"
            if len(batches) == 1
            else f"LLM filter ({batch_idx + 1}/{len(batches)})"
        )
        kept = _llm_prefilter_records_batch(batch_records, criteria, batch_label=label)
        if kept is None:
            return None
        all_kept.extend(kept)

    dropped = len(records) - len(all_kept)
    if dropped or all_kept:
        log_event(
            "SYS",
            f"LLM filter: kept {len(all_kept)}, removed {dropped}.",
        )
    return all_kept


def _is_primary_content_row(rec: Dict) -> bool:
    """Main-pane content (songs, tracks, cards) — not sidebar playlist/library chrome."""
    rt = _record_type_token(rec)
    if rt in ("playlist", "library_item", "nav_item", "sidebar_item"):
        return False
    if rt in ("song", "track", "table_row", "list_item", "card", "product_card", "comment", "post"):
        return True
    fields = rec.get("fields")
    if isinstance(fields, dict):
        keys = {_normalize_match_key(str(k)) for k in fields}
        if keys & {"title", "artist", "album", "duration", "track", "song", "name"}:
            return True
    return rt not in _NON_TABLE_RECORD_TYPES or bool((rec.get("text") or "").strip())


def _prefilter_fallback_primary_content(records: List[Dict]) -> List[Dict]:
    """When LLM drops everything on a context query, keep main-list content rows."""
    if not _is_context_extraction_query():
        return []
    kept = [r for r in records if _is_primary_content_row(r)]
    return kept


def apply_intent_prefilter(records: List[Dict]) -> Optional[List[Dict]]:
    """
    LLM filter — row filter: text-only LLM. Intent/typos resolved at Startup VLM (screenshot + message).
    """
    if not records:
        return []
    if not PREFILTER_USE_LLM_ONLY:
        log_event("SYS", "PREFILTER_USE_LLM_ONLY is False — legacy structured path removed; using LLM.")
    if not _query_needs_prefilter():
        return records

    log_progress("Applying your search criteria…")
    result = llm_prefilter_records(records)
    if result is None:
        return None
    if len(result) == 0 and records:
        fallback = _prefilter_fallback_primary_content(records)
        if fallback:
            log_event(
                "SYS",
                f"LLM filter fallback: kept {len(fallback)} row(s) in main content list.",
            )
            return fallback
    return result


# =============================================================================
# Record shape (VLM JSON items → canonical dicts with required `text`)
# =============================================================================


def _coerce_fields(raw) -> Optional[Dict[str, str]]:
    if not isinstance(raw, dict):
        return None
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if v is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, (dict, list)):
            out[key] = json.dumps(v, ensure_ascii=False)
        else:
            s = str(v).strip()
            if s:
                out[key] = s
    return out or None


def _fields_to_canonical_text(fields: Dict[str, str]) -> str:
    return " | ".join(f"{k}: {v}" for k, v in fields.items())


def normalize_record(item) -> Optional[Dict]:
    """Prefer structured fields; always ensure text exists. Never raises."""
    if not isinstance(item, dict):
        return None

    passthrough_keys = ("box_2d", "bbox_pixels")
    out: Dict = {k: item[k] for k in passthrough_keys if k in item}

    fields = _coerce_fields(item.get("fields"))
    rt = item.get("record_type")
    record_type = str(rt).strip() if rt is not None and str(rt).strip() else None

    text = (item.get("text") or "").strip()
    if not text and fields:
        text = _fields_to_canonical_text(fields)
    if not text:
        text = (item.get("summary") or "").strip()
    if not text:
        return None

    out["text"] = text
    summary = (item.get("summary") or "").strip()
    if summary:
        out["summary"] = summary
    if fields:
        out["fields"] = fields
        out["record_type"] = record_type or "generic"
    elif record_type:
        out["record_type"] = record_type

    return out


def normalize_items(items: List[Dict]) -> List[Dict]:
    normalized: List[Dict] = []
    for item in items:
        rec = normalize_record(item)
        if rec:
            normalized.append(rec)
    return normalized


def _normalize_dedupe_cell_value(value: str) -> str:
    """Normalize one cell for whole-row dedupe (checkbox/spacing/currency tolerant)."""
    raw = str(value).strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if re.fullmatch(r"\[\s*\]", lowered) or lowered == "[]":
        return "__unchecked__"
    if re.fullmatch(r"\[\s*x\s*\]", lowered) or lowered in {"[x]", "x"}:
        return "__checked__"
    folded = _normalize_match_value(raw)
    return folded or lowered


def _record_cell_values(rec: Dict) -> List[str]:
    """Normalized cell values for one row (from fields or pipe-separated text)."""
    values: List[str] = []
    fields = rec.get("fields")
    if isinstance(fields, dict) and fields:
        for v in fields.values():
            if v is None:
                continue
            nv = _normalize_dedupe_cell_value(str(v))
            if nv:
                values.append(nv)
        return values

    text = (rec.get("text") or "").strip()
    if "|" in text:
        for part in text.split("|"):
            nv = _normalize_dedupe_cell_value(part.strip())
            if nv:
                values.append(nv)
    elif text:
        nv = _normalize_dedupe_cell_value(text)
        if nv:
            values.append(nv)
    return values


def _record_fingerprint_cell_values(record: Dict) -> List[str]:
    """Every visible cell value for this row — complete fingerprint tokens (stable order)."""
    fields = record.get("fields")
    if isinstance(fields, dict) and fields:
        ordered_keys = sorted(fields.keys(), key=lambda k: _normalize_match_key(str(k)))
        out: List[str] = []
        for k in ordered_keys:
            v = fields[k]
            if v is None:
                continue
            s = str(v).strip()
            if s:
                out.append(s)
        if out:
            return out

    text = (record.get("text") or "").strip()
    if "|" in text:
        parts: List[str] = []
        for part in text.split("|"):
            s = part.strip()
            if ":" in s:
                s = s.split(":", 1)[1].strip()
            if s:
                parts.append(s)
        if parts:
            return parts
    if text:
        return [text]
    return []


def _record_complete_fingerprint(record: Dict) -> str:
    """Single string fingerprint — same basis as OCR row matching."""
    parts = _record_fingerprint_cell_values(record)
    if parts:
        return " | ".join(parts)
    return (record.get("text") or "").strip()


def _record_discriminant_values(record: Dict) -> List[str]:
    """Alias: full row fingerprint tokens (not a subset of keywords)."""
    return _record_fingerprint_cell_values(record)


def _record_ocr_must_include(record: Dict) -> List[str]:
    """OCR must match the complete row fingerprint — every cell value, not ID/name only."""
    return _record_fingerprint_cell_values(record)


def _ocr_text_has_value(ocr_key: str, value: str) -> bool:
    vk = _ocr_text_key(value)
    if not vk or not ocr_key:
        return False
    return vk in ocr_key


_ROW_ID_VALUE_RE = re.compile(r"^[a-z]{1,4}\d{5,}$")


def _record_stable_row_id(rec: Dict) -> Optional[str]:
    """
    Stable row key when present (e.g. PDB-14404239).
    Used with whole-row fingerprint so re-reads still dedupe if one column differs.
    """
    fields = rec.get("fields")
    if isinstance(fields, dict):
        for k, v in fields.items():
            if v is None:
                continue
            nk = _normalize_match_key(str(k))
            if nk == "id" or (nk.endswith("id") and len(nk) > 2):
                tok = _normalize_dedupe_cell_value(str(v))
                if tok and len(tok) >= 5:
                    return tok

    for v in _record_cell_values(rec):
        compact = _normalize_match_value(str(v))
        if _ROW_ID_VALUE_RE.match(compact):
            return compact
    return None


def record_fingerprint(rec: Dict) -> str:
    """
    Stable whole-row identity for dedupe across scrolls.
    All cell values must match together (sorted so column-header renames are ignored).
    """
    values = _record_cell_values(rec)
    if not values:
        return ""
    return "|".join(sorted(values))


def _record_already_saved(
    rec: Dict,
    *,
    known_fingerprints: Set[str],
    known_row_ids: Set[str],
) -> bool:
    fp = record_fingerprint(rec)
    rid = _record_stable_row_id(rec)
    if fp and fp in known_fingerprints:
        return True
    if rid and rid in known_row_ids:
        return True
    return False


def _is_table_extraction_context() -> bool:
    """Set at startup by VLM/LLM from screenshot layout (not regex)."""
    return content_is_table


def _should_use_full_screen_extract(candidates: Optional[List[Dict]] = None) -> bool:
    """Spreadsheets: read every visible row on each screen; dedupe in code (not frame diff)."""
    if not TABLE_USE_FULL_SCREEN_EXTRACT:
        return False
    return _use_table_mode(candidates)


def _record_type_token(rec: Dict) -> str:
    return (rec.get("record_type") or "").strip().lower().replace("-", "_").replace(" ", "_")


def _is_non_table_record(rec: Dict) -> bool:
    rt = _record_type_token(rec)
    if rt in _NON_TABLE_RECORD_TYPES:
        return True
    if rt in _TABLE_RECORD_TYPES:
        return False
    if "card" in rt or "playlist" in rt or "list" in rt or "song" in rt:
        return True
    fields = rec.get("fields")
    if not isinstance(fields, dict):
        return True
    return len(fields) < 4


def _candidates_dominantly_non_table(candidates: List[Dict]) -> bool:
    """True when extracted items look like app list/cards, not spreadsheet rows."""
    if not candidates:
        return False
    non_table = sum(1 for c in candidates if _is_non_table_record(c))
    return non_table >= max(1, (len(candidates) + 1) // 2)


def _use_table_mode(candidates: Optional[List[Dict]] = None) -> bool:
    """
    Table mode only when startup VLM/LLM set content_is_table from layout.
    Never promote list/card screens via a loose field-count heuristic.
    If startup said table but rows look like app list items, downgrade to list mode.
    """
    if not _is_table_extraction_context():
        return False
    if candidates and _candidates_dominantly_non_table(candidates):
        log_event(
            "SYS",
            "Layout override: extracted items look like list/card UI — using list mode "
            "(not spreadsheet table).",
        )
        return False
    return True


def _parse_vlm_items_json(text: str) -> List[Dict]:
    t = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(t)
        items = data.get("items", [])
        return items if isinstance(items, list) else []
    except Exception:
        log_event("SYS", "Could not read model response (invalid JSON).")
        log_debug(t[:800])
        return []


def parse_vlm_items(text: str) -> List[Dict]:
    return normalize_items(_parse_vlm_items_json(text))


def _apply_scroll_focus_from_vlm_json(data: Dict, screenshot: Image.Image) -> None:
    """scroll_focus_2d from VLM 2 only (sole in-loop scroll-position source)."""
    global last_scroll_focus_logical
    focus = scroll_focus_json_to_logical(screenshot, data)
    if focus is not None:
        last_scroll_focus_logical = focus


def _salvage_vlm2_items_from_text(text: str) -> Tuple[Optional[List[float]], List[Dict]]:
    """
    Recover complete items from truncated VLM 2 JSON (output cut mid-record).
    Uses incremental JSON decode on the items array.
    """
    t = text.strip().replace("```json", "").replace("```", "").strip()
    scroll_focus: Optional[List[float]] = None
    m = re.search(
        r'"scroll_focus_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]',
        t,
    )
    if m:
        scroll_focus = [float(m.group(1)), float(m.group(2))]

    items: List[Dict] = []
    key = '"items"'
    ki = t.find(key)
    if ki < 0:
        return scroll_focus, items
    arr_start = t.find("[", ki + len(key))
    if arr_start < 0:
        return scroll_focus, items

    decoder = json.JSONDecoder()
    pos = arr_start + 1
    while pos < len(t):
        while pos < len(t) and t[pos] in " \t\n\r,":
            pos += 1
        if pos >= len(t) or t[pos] == "]":
            break
        try:
            obj, end = decoder.raw_decode(t, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            items.append(obj)
        pos = end
    return scroll_focus, items


def _parse_vlm2_items_strict_factory(screenshot: Image.Image):
    """Parse VLM 2 items JSON; optional scroll_focus_2d; salvages truncated responses."""

    def _parse(text: str) -> List[Dict]:
        t = text.strip().replace("```json", "").replace("```", "").strip()
        data: Optional[Dict] = None
        try:
            parsed = json.loads(t)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            scroll_focus, items = _salvage_vlm2_items_from_text(t)
            if items:
                data = {"items": items}
                if scroll_focus is not None:
                    data["scroll_focus_2d"] = scroll_focus
                log_event(
                    "SYS",
                    f"VLM 2 JSON repair: salvaged {len(items)} item(s) from truncated response.",
                )
            if data is None:
                raise
        if data is None or not isinstance(data, dict):
            raise ValueError("expected JSON object")
        _apply_scroll_focus_from_vlm_json(data, screenshot)
        items = data.get("items", [])
        if not isinstance(items, list):
            raise ValueError("items must be a list")
        return normalize_items(items)

    return _parse


# =============================================================================
# VLM 1 — scroll / end-of-list cues (two-frame compare JSON)
# =============================================================================


def _parse_bool_cue(value) -> bool:
    if value is True:
        return True
    if value is False or value is None:
        return False
    s = str(value).strip().lower()
    return s in ("true", "yes", "y", "1")


def _parse_stop_cues_response(text: str) -> Dict:
    """Parse VLM 1 JSON. Safe defaults = keep scrolling."""
    out: Dict = {
        "frames_identical": False,
        "scroll_bar_at_end": False,
        "has_more_scrollable_content": True,
        "empty_sheet_or_document": False,
        "reasoning": "",
    }
    t = text.strip().replace("```json", "").replace("```", "").strip()
    if not t:
        return out
    try:
        data = json.loads(t)
    except Exception:
        log_debug("[VLM 1] JSON parse failed; treating as not at end.")
        log_debug(t[:400])
        return out
    if not isinstance(data, dict):
        return out

    cues = data.get("visual_cues")
    if isinstance(cues, dict):
        if "frames_identical" in cues:
            out["frames_identical"] = _parse_bool_cue(cues["frames_identical"])
        if "scroll_bar_at_end" in cues:
            out["scroll_bar_at_end"] = _parse_bool_cue(cues["scroll_bar_at_end"])
        if "has_more_scrollable_content" in cues:
            out["has_more_scrollable_content"] = _parse_bool_cue(
                cues["has_more_scrollable_content"]
            )
        if "empty_sheet_or_document" in cues:
            out["empty_sheet_or_document"] = _parse_bool_cue(cues["empty_sheet_or_document"])

    if "identical" in data:
        out["frames_identical"] = _parse_bool_cue(data["identical"])
    if "frames_identical" in data:
        out["frames_identical"] = _parse_bool_cue(data["frames_identical"])
    if "scroll_bar_at_end" in data:
        out["scroll_bar_at_end"] = _parse_bool_cue(data["scroll_bar_at_end"])
    if "has_more_scrollable_content" in data:
        out["has_more_scrollable_content"] = _parse_bool_cue(data["has_more_scrollable_content"])
    if "empty_sheet_or_document" in data:
        out["empty_sheet_or_document"] = _parse_bool_cue(data["empty_sheet_or_document"])

    out["reasoning"] = str(data.get("reasoning", data.get("summary", ""))).strip()

    return out


def _parse_stop_cues_strict(text: str) -> Dict:
    """Parse VLM 1 JSON; raises on invalid response (triggers retry)."""
    t = text.strip().replace("```json", "").replace("```", "").strip()
    if not t:
        raise ValueError("empty response body")
    data = json.loads(t)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    cues = data.get("visual_cues")
    if not isinstance(cues, dict) and not any(
        k in data for k in ("frames_identical", "identical", "scroll_bar_at_end", "has_more_scrollable_content")
    ):
        raise ValueError("missing visual_cues")
    return _parse_stop_cues_response(text)


# =============================================================================
# Scroll loop — consecutive "empty document" confirmations before stopping
# =============================================================================


def _scroll_end_detected(stop_cues: Dict) -> bool:
    """True when VLM 1 reports the scrollbar / list is at the bottom."""
    return stop_cues.get("scroll_bar_at_end") is True


def _scroll_end_cue_action(stop_cues: Dict) -> str:
    """
    Track end-of-list (scrollbar at bottom) confirmations.
    Returns: "stop" | "process" (first suspicion — analyze this screen) | "none".
    """
    global scroll_end_streak
    if not _scroll_end_detected(stop_cues):
        scroll_end_streak = 0
        return "none"

    scroll_end_streak += 1
    if scroll_end_streak >= STOP_SCROLL_END_ITERATIONS:
        log_event("OUT", "Finished — reached the end of the list (confirmed).")
        return "stop"

    log_event(
        "SYS",
        f"End of list suspected ({scroll_end_streak}/{STOP_SCROLL_END_ITERATIONS}) "
        "— will analyze this screen, then scroll once to confirm…",
    )
    return "process"


def _empty_document_cue_action(is_empty: bool) -> str:
    """Returns: "stop" | "process" (first empty — analyze this screen) | "none"."""
    global empty_document_streak
    if not is_empty:
        empty_document_streak = 0
        return "none"

    empty_document_streak += 1
    if empty_document_streak >= STOP_EMPTY_DOCUMENT_ITERATIONS:
        log_event("OUT", "Finished — document has no records to extract.")
        return "stop"

    log_event(
        "SYS",
        f"Empty document suspected ({empty_document_streak}/{STOP_EMPTY_DOCUMENT_ITERATIONS}) "
        "— will analyze this screen, then scroll once to confirm…",
    )
    return "process"


def _identical_frames_cue_action(stop_cues: Dict) -> str:
    """Returns: "stop" | "process" (first unchanged — analyze this screen) | "none"."""
    global consecutive_identical_frames
    if stop_cues.get("frames_identical") is not True:
        consecutive_identical_frames = 0
        return "none"

    consecutive_identical_frames += 1
    if consecutive_identical_frames >= STOP_IDENTICAL_ITERATIONS:
        log_event("OUT", "Finished — no more content.")
        return "stop"

    log_event(
        "SYS",
        f"Screen unchanged ({consecutive_identical_frames}/{STOP_IDENTICAL_ITERATIONS}) "
        "— will analyze this screen, then scroll once to confirm…",
    )
    return "process"


# =============================================================================
# Geometry — HiDPI scaling, box_2d ↔ pixels ↔ pyautogui logical coords
# =============================================================================


def get_scaling_factor(screenshot: Image.Image) -> float:
    """Physical screenshot pixels vs logical desktop (HiDPI). Same as main.py."""
    screen_width, screen_height = pyautogui.size()
    physical_width, physical_height = screenshot.size
    return physical_width / screen_width


def box_2d_to_pixel_rect(box_2d, pil_img: Image.Image) -> Tuple[int, int, int, int]:
    """Map normalized 0–1000 box_2d [ymin, xmin, ymax, xmax] to pixel rect on the image."""
    w, h = pil_img.size
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    left = int(xmin * w / 1000)
    top = int(ymin * h / 1000)
    right = int(xmax * w / 1000)
    bottom = int(ymax * h / 1000)
    return left, top, right, bottom


def pixel_rect_to_box_2d(
    left: int, top: int, right: int, bottom: int, pil_img: Image.Image
) -> List[float]:
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        max(0.0, min(1000.0, top * 1000.0 / h)),
        max(0.0, min(1000.0, left * 1000.0 / w)),
        max(0.0, min(1000.0, bottom * 1000.0 / h)),
        max(0.0, min(1000.0, right * 1000.0 / w)),
    ]


def box_2d_to_logical_rect(box_2d, screenshot: Image.Image, scale: float) -> Tuple[float, float, float, float]:
    """Logical screen rectangle (left, top, right, bottom) for pyautogui. Same as main.py."""
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    w, h = screenshot.size
    l_left = (xmin * w / 1000) / scale
    l_top = (ymin * h / 1000) / scale
    l_right = (xmax * w / 1000) / scale
    l_bottom = (ymax * h / 1000) / scale
    if l_right < l_left:
        l_left, l_right = l_right, l_left
    if l_bottom < l_top:
        l_top, l_bottom = l_bottom, l_top
    return l_left, l_top, l_right, l_bottom


def _clamp_logical_point(x: float, y: float) -> Tuple[float, float]:
    sw, sh = pyautogui.size()
    return max(0, min(sw - 1, x)), max(0, min(sh - 1, y))


def scroll_focus_json_to_logical(
    screenshot: Image.Image,
    data: Dict,
) -> Optional[Tuple[float, float]]:
    """Map startup VLM scroll_focus_* fields to logical (x, y) for pyautogui.moveTo."""
    scale = get_scaling_factor(screenshot)
    w, h = screenshot.size

    pt = data.get("scroll_focus_2d")
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        if len(pt) == 4:
            ymin, xmin, ymax, xmax = (float(v) for v in pt)
            y_norm = (ymin + ymax) / 2
            x_norm = (xmin + xmax) / 2
        else:
            y_norm, x_norm = float(pt[0]), float(pt[1])
        lx = (x_norm * w / 1000) / scale
        ly = (y_norm * h / 1000) / scale
        return _clamp_logical_point(lx, ly)

    box = data.get("scroll_focus_box_2d")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        l_left, l_top, l_right, l_bottom = box_2d_to_logical_rect(box, screenshot, scale)
        return _clamp_logical_point((l_left + l_right) / 2, (l_top + l_bottom) / 2)

    return None


# =============================================================================
# Startup VLM — user goal text (scroll_focus once at startup; in-loop scroll = VLM 2)
# =============================================================================


def move_mouse_to_scroll_focus(
    focus: Optional[Tuple[float, float]],
    *,
    reason: str = "scroll area",
) -> None:
    """Move cursor to scroll focus; fallback to screen center."""
    global last_scroll_focus_logical
    if focus is None:
        sw, sh = pyautogui.size()
        focus = _clamp_logical_point(sw / 2, sh / 2)
        log_debug(f"Mouse moved to screen center ({reason} fallback).")
    else:
        log_debug(f"Mouse moved to {reason} ({focus[0]:.0f}, {focus[1]:.0f}).")
    last_scroll_focus_logical = focus
    pyautogui.moveTo(focus[0], focus[1], duration=0.25)


def parse_user_intent_vlm(
    screenshot: Image.Image,
    raw: str,
) -> Optional[ParsedUserIntent]:
    """Startup VLM: intent from screenshot + message (no record extraction)."""
    if not raw or not raw.strip():
        return None

    prompt = f"""You see one screenshot of the user's screen.

User message:
{raw}

Do NOT extract records or cell data. Parse goal and UI only.

1) Intent for later vision steps: user_filter, target_count, filter_match_value, filter_match_column, filter_rule, content_is_table.
2) scroll_focus_2d: point in PRIMARY scrollable area for mouse-wheel scrolling.

TYPO (required when screenshot is attached): Read the grid cells in the filter column. If the user misspelled a word (coffeeee, coffe), user_filter MUST state the intended term from on-screen values (e.g. "records where Description is coffee") — never echo the typo. filter_match_value must be null for Description/Name/Title/Item text searches.

{_CONTENT_IS_TABLE_STARTUP_GUIDANCE}

{_PREFILTER_CONTEXT_STARTUP_GUIDANCE}

{_STARTUP_INTENT_JSON_FIELDS}
"""

    return request_vlm_json(
        "Startup VLM",
        [prompt, screenshot],
        lambda text: _parse_startup_intent_json(text, screenshot=screenshot, raw=raw),
        failure_returns=None,
    )


def parse_user_intent_text_llm(raw: str) -> Optional[ParsedUserIntent]:
    """Text LLM fallback when Startup VLM fails."""
    if not raw or not raw.strip():
        return None

    prompt = f"""Parse the user's extraction goal from their message (no screenshot).

User message:
{raw}

Without a screenshot, prefer content_is_table false unless the message clearly refers to a spreadsheet/Excel/Sheets/grid document.

{_CONTENT_IS_TABLE_STARTUP_GUIDANCE}

{_PREFILTER_CONTEXT_STARTUP_GUIDANCE}

{_STARTUP_INTENT_JSON_FIELDS}
"""

    return request_vlm_json(
        "Startup LLM",
        [prompt],
        lambda text: _parse_startup_intent_json(text, screenshot=None, raw=raw),
        failure_returns=None,
    )


def resolve_user_intent(screenshot: Image.Image, raw: str) -> ParsedUserIntent:
    """Startup VLM + text LLM merged; no regex."""
    vlm_intent = parse_user_intent_vlm(screenshot, raw)
    text_intent = parse_user_intent_text_llm(raw)

    if vlm_intent is None and text_intent is None:
        log_event("SYS", "Startup VLM and text LLM failed — using raw message only.")
        return _minimal_intent_from_message(raw)

    merged = merge_parsed_intents(vlm_intent, text_intent, raw)
    merged = _sanitize_startup_intent(merged)
    if vlm_intent and text_intent:
        log_debug("Startup intent: VLM (screenshot) + text LLM merged.")
    elif vlm_intent:
        log_debug("Startup intent: from screenshot VLM.")
    else:
        log_debug("Startup intent: from text LLM.")
    if merged.filter_match_value is None and (
        vlm_intent and vlm_intent.filter_match_value
    ):
        log_debug(
            "Startup: cleared literal filter_match for text/description search "
            "(semantic intent + typo tolerance)."
        )
    return merged


def reposition_mouse_for_scroll() -> None:
    """Move to last scroll point (Startup VLM once, then VLM 2 each screen)."""
    if last_scroll_focus_logical is not None:
        x, y = last_scroll_focus_logical
        pyautogui.moveTo(x, y, duration=0.2)
        log_debug(f"Mouse repositioned to scroll area ({x:.0f}, {y:.0f}) before scroll.")
        return
    sw, sh = pyautogui.size()
    x, y = _clamp_logical_point(sw / 2, sh / 2)
    pyautogui.moveTo(x, y, duration=0.2)
    log_debug("Mouse repositioned to screen center before scroll.")


def perform_scroll_step() -> None:
    """Move to scroll focus, then wheel-scroll (ensures the correct pane scrolls)."""
    reposition_mouse_for_scroll()
    pyautogui.scroll(SCROLL_AMOUNT)
    time.sleep(SCROLL_DELAY)


def run_startup_once() -> None:
    """Capture once; move to scroll area once, then VLM + LLM set intent globals."""
    log_event("SYS", "Reading your goal…")
    screenshot = capture_screen()
    intent = resolve_user_intent(screenshot, user_message)
    apply_parsed_user_intent(intent)
    if intent.scroll_focus is not None:
        move_mouse_to_scroll_focus(intent.scroll_focus, reason="scroll area")
    else:
        move_mouse_to_scroll_focus(None, reason="scroll area")
    log_debug(f"Looking for: {user_filter or user_message}")
    if target_count is not None:
        log_debug(f"Stop after collecting {target_count} record(s).")
    else:
        log_debug("No record limit — will scroll until the list ends.")
    if _query_needs_prefilter():
        log_debug("Row filter: LLM filter will apply your search criteria.")
    else:
        log_debug("No row-level filter — keeping all extracted rows on each screen.")
    if _is_context_extraction_query():
        log_debug("Context: items in the open view (playlist/page/list).")
    if required_match_value and required_match_column:
        log_debug(f"Startup hint: {required_match_column} = '{required_match_value}'")
    if prefilter_rule:
        log_debug(f"Startup filter_rule hint: {prefilter_rule.get('type', '')}")
    if content_is_table:
        log_debug("Spreadsheet grid mode — full visible rows per screen.")
    else:
        log_debug("List/card app UI mode — scroll diff extraction (not workbook grid).")
    if box_target_scope == "field_only":
        attr = box_target_attribute or "requested attribute"
        log_debug(f"VLM 3 box scope: field only — mark «{attr}», not full row/card.")
    elif box_target_scope == "full_record":
        log_debug("VLM 3 box scope: full record — mark entire row/card/entry.")
# =============================================================================
# Visual feedback — move mouse around boxes; save annotated screenshots
# =============================================================================


def perform_rectangular_mouse_trace(box_2d, screenshot: Image.Image, scale: float) -> None:
    """Move-only trace: TL → TR → BR → BL → TL in logical screen coords (main.py)."""
    l_left, l_top, l_right, l_bottom = box_2d_to_logical_rect(box_2d, screenshot, scale)
    sw, sh = pyautogui.size()

    def clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    l_left = clamp(l_left, 0, sw - 1)
    l_right = clamp(l_right, 0, sw - 1)
    l_top = clamp(l_top, 0, sh - 1)
    l_bottom = clamp(l_bottom, 0, sh - 1)

    corners = [
        (l_left, l_top),
        (l_right, l_top),
        (l_right, l_bottom),
        (l_left, l_bottom),
        (l_left, l_top),
    ]
    pyautogui.moveTo(corners[0][0], corners[0][1], duration=0.2)
    for i in range(len(corners) - 1):
        x0, y0 = corners[i]
        x1, y1 = corners[i + 1]
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        dur = max(0.12, min(0.55, 0.0018 * dist))
        pyautogui.moveTo(x1, y1, duration=dur)


def move_cursor_over_records(screenshot: Image.Image, records: List[Dict]) -> None:
    scale = get_scaling_factor(screenshot)
    for r in records:
        box = r.get("box_2d")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            perform_rectangular_mouse_trace(box, screenshot, scale)
            time.sleep(CURSOR_TRACE_PAUSE)


def render_annotated_image(
    screenshot: Image.Image,
    records: List[Dict],
) -> Tuple[Image.Image, int]:
    """Draw red boxes + labels on a copy; set bbox_pixels on records. Does not save."""
    img = screenshot.copy().convert("RGB")
    if not records:
        return img, 0
    draw = ImageDraw.Draw(img)
    drawn = 0
    for r in records:
        box_2d = r.get("box_2d")
        if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
            continue
        left, top, right, bottom = box_2d_to_pixel_rect(box_2d, img)
        if right <= left or bottom <= top:
            continue
        r["bbox_pixels"] = [left, top, right, bottom]
        draw.rectangle([left, top, right, bottom], outline="red", width=4)
        label = (r.get("text") or "")[:48]
        if box_target_scope == "field_only":
            field_label = _record_field_target_value(r)
            if field_label:
                label = field_label[:48]
        draw.text((left, max(0, top - 18)), label, fill="red")
        drawn += 1
    return img, drawn


def annotate_image(screenshot: Image.Image, records: List[Dict], output_path: str) -> int:
    """Draw boxes on a copy of the screenshot. Saves only if at least one box was drawn."""
    img, drawn = render_annotated_image(screenshot, records)
    if drawn > 0:
        _ensure_dir_for_file(output_path)
        img.save(output_path)
    return drawn


# =============================================================================
# Shared VLM prompt fragments (visibility rules → VLM 2 structure → VLM 3 bbox stage)
# =============================================================================

_STRICT_VISIBILITY_LEGIBILITY_RULE = """
COMPLETE VISIBILITY & LEGIBILITY ONLY (critical — never violate):

Do not extract, use, or infer any data that is partially visible, blurred, cut off, obscured, cropped, or not fully readable.
Only capture information that is completely visible, clear, and confidently legible.
Ignore any incomplete, half-visible, or uncertain data entries entirely.
Example, if a card has image and text but the text is cut off at the bottom of the screen, do not return that card at all until it is fully visible after scroll. 
See the patterns of fully visible card to understand whether card is fully visible or not. If you cannot read the entire content of a card with confidence, do not return it.

HALF-VISIBLE CARDS / ROWS (strict):
- If half of a card, row, comment, or table line is on screen and the other half is cut off by the viewport edge, strictly make sure NOT to use the visible half — omit the entire entry.
- Do not guess, interpolate, or reconstruct missing text, columns, or fields from a cropped portion.
- Defer to a later scroll when the whole unit is fully on screen before extracting it.

VIEWPORT & QUALITY:
- Exclude anything clipped at the top, bottom, or sides of the screenshot.
- Exclude blurred, low-contrast, overlapped, or obscured content where you cannot read every required part with confidence.

UNCERTAINTY:
- If any part of an entry is unreadable or ambiguous, skip the whole entry (do not return partial fields).

CHROME:
- Fixed headers, toolbars, and nav chrome are not data records.
"""

# Used by VLM 2 structure block (same rules).
_VLM2_FULLY_VISIBLE_RULE = _STRICT_VISIBILITY_LEGIBILITY_RULE

_VLM2_TABLE_ROW_RULES = """
SPREADSHEET / WORKBOOK GRID (only when main content is a real cell grid — Excel/Sheets-style):
- ONE horizontal data row = ONE item. Never merge two rows or split one row across items.
- Do NOT extract header rows (column titles) as data unless they are clearly data rows.
- `fields`: use exact on-screen column headers as keys; copy cell values character-for-character.
- `text`: REQUIRED — join cell values left-to-right with " | " using the same characters as on screen.
- `record_type`: MUST be "table_row" for workbook grid rows only.
- Skip a row entirely if any required cell in that row is clipped or unreadable.
- Omit `summary` for table_row items (fields + text only — keeps JSON compact).
"""

_VLM2_LIST_CARD_RULES = """
LIST / CARD / APP UI (when main content is NOT a spreadsheet workbook):
- ONE card, playlist line, song row, post, product tile, or list item = ONE item.
- Do NOT use record_type "table_row" for app lists (media, feeds, sidebars, chat, e-commerce).
- Use record_type that matches the UI: playlist, list_item, song, card, comment, product_card, etc.
- `fields`: named parts from labels on screen (Title, Artist, Album, Author, etc.) — not necessarily a rigid grid.
- `text`: REQUIRED — one line summarizing the item as shown.
- Do NOT treat sidebar library entries as the main data table unless that is clearly the user's target pane.
"""

_VLM2_STRUCTURE_BASE = """
You are VLM 2: extract text structure only. VLM 3 adds box_2d for filtered rows (localization only).
Do NOT apply user topic/filter here. Do NOT return coordinates.
"""


def _vlm2_structure_instructions() -> str:
    """VLM 2 shape rules — spreadsheet vs list/card depends on table mode."""
    if _use_table_mode():
        mode_rules = _VLM2_TABLE_ROW_RULES
    else:
        mode_rules = _VLM2_LIST_CARD_RULES
    return (
        _VLM2_STRUCTURE_BASE
        + _VLM2_FULLY_VISIBLE_RULE
        + mode_rules
        + """
For EVERY fully visible record return (when possible):
- record_type: accurate type for the UI (see mode rules above)
- fields: object — split visible content into named parts (column headers / UI labels as keys)
- text: REQUIRED — one canonical single-line string (not a multi-line blob if fields exist)
- summary: optional one short line

If you cannot split into fields confidently, return text + summary only (legacy shape is fine).
Never omit text. Never return box_2d or any coordinates. Never return invalid JSON.
"""
    )


# =============================================================================
# VLM 2 — extract visible rows (text only, no user filter)
# =============================================================================

def _processed_records_prompt_block() -> str:
    """Records already saved — VLM must not return these again (when cross-scroll dedupe is on)."""
    if not dedupe_across_scrolls or not all_records:
        return "(none)"

    table_mode = _use_table_mode(all_records)
    entries: List[Dict] = []
    for r in all_records[-80:]:
        fp = record_fingerprint(r)
        if not fp:
            continue
        entry: Dict = {"id": fp}
        fields = r.get("fields")
        if isinstance(fields, dict) and fields:
            entry["fields"] = fields
        text = (r.get("text") or "").strip()
        if text:
            entry["text"] = text
        entries.append(entry)

    if not entries:
        return "(none)"

    if table_mode:
        header = (
            "TABLE — already extracted rows (do NOT return again):\n"
            "A row is duplicate if ALL column values in `fields` match any entry below "
            "(ignore wording differences in `text`). Never re-extract a row above/below "
            "because one cell value matches.\n"
        )
    else:
        header = "Already processed records (do NOT return again):\n"

    blob = json.dumps(entries, ensure_ascii=False, indent=2)
    if len(blob) > 10000:
        blob = blob[:10000] + "\n... (truncated)"
    return header + blob


def _vlm2_table_focus_note() -> str:
    if not _use_table_mode():
        return ""
    full = _should_use_full_screen_extract()
    mode = (
        "Extract EVERY fully visible DATA row on this screenshot (one item per table row). "
        "Include rows even if they also appeared on a prior scroll — duplicates are removed in code. "
        "Do not skip rows because they look similar to a previous screen."
        if full
        else "Extract each fully visible DATA row once."
    )
    return (
        f"\nFOCUS: Main content is a SPREADSHEET/WORKBOOK grid. {mode} "
        "Use record_type table_row and exact column headers in fields.\n"
    )


def _vlm2_list_focus_note() -> str:
    if _use_table_mode():
        return ""
    return (
        "\nFOCUS: Main content is LIST/CARD app UI (not a spreadsheet). "
        "Extract each visible card, list item, song row, or post — use list/card record_types, "
        "NOT table_row. Prefer the PRIMARY scrollable pane the user is viewing.\n"
    )


def _filter_out_already_processed(records: List[Dict]) -> List[Dict]:
    """Drop rows saved on any of the last DEDUPE_LAST_N_SCREENS screenshot steps."""
    if not dedupe_across_scrolls:
        return records
    known_fps = _union_recent_dedupe_fingerprints()
    known_ids = _union_recent_dedupe_row_ids()
    if not known_fps and not known_ids:
        return records

    log_progress(
        f"Skipping already processed rows"
       
    )

    kept: List[Dict] = []
    batch_fps: Set[str] = set()
    batch_ids: Set[str] = set()
    for r in records:
        if _record_already_saved(
            r,
            known_fingerprints=known_fps | batch_fps,
            known_row_ids=known_ids | batch_ids,
        ):
            continue
        fp = record_fingerprint(r)
        rid = _record_stable_row_id(r)
        if fp:
            batch_fps.add(fp)
        if rid:
            batch_ids.add(rid)
        kept.append(r)
    dropped = len(records) - len(kept)
    if dropped:
        log_debug(
            f"Skipped {dropped} row(s) already saved in the last "
            f"{len(recent_screen_dedupe)} screenshot step(s).",
        )
    return kept


def extract_visible_screen(current: Image.Image, *, label: str = "VLM 2 (screen)") -> Optional[List[Dict]]:
    """All fully visible rows on the current screenshot (no user filter, no boxes)."""
    sheet_note = (
        "\nExtract ALL fully visible DATA rows in the workbook grid on this screenshot.\n"
        if _use_table_mode()
        else ""
    )
    prompt = f"""
VLM 2 extraction only. Ignore user intent. No bounding boxes.
{_vlm2_table_focus_note()}{_vlm2_list_focus_note()}

ONE screenshot (current viewport). Extract every distinct record/row/line/card that passes COMPLETE VISIBILITY & LEGIBILITY ONLY (below).
Omit any card/row that is half-visible, clipped, cropped, blurred, or not fully readable — do not extract from the visible portion only.
{sheet_note}
ALREADY PROCESSED (skip only exact duplicates — same ID and column values as below):
{_processed_records_prompt_block()}

{_vlm2_structure_instructions()}

Return STRICT JSON only:

{{"scroll_focus_2d": [y, x], "items": [{{"record_type": "...", "fields": {{"key": "value"}}, "text": "...", "summary": "..."}}]}}

scroll_focus_2d (required): normalized 0-1000 center of PRIMARY scrollable pane on this image (where mouse wheel should scroll) — not sidebar/chrome.
"""
    return request_vlm_json(
        label,
        [prompt, current],
        _parse_vlm2_items_strict_factory(current),
        failure_returns=None,
        config=_VLM2_EXTRACT_GENERATION_CONFIG,
    )


def extract_first_screen(current: Image.Image) -> Optional[List[Dict]]:
    """First frame: all visible rows."""
    return extract_visible_screen(current, label="VLM 2 (first screen)")


def ask_scroll_stop_cues(previous: Image.Image, current: Image.Image) -> Optional[Dict]:
    """VLM 1: compare consecutive frames for end-of-scroll cues only (no extraction)."""
    goal = user_message.strip() or user_filter.strip() or "records in the main content"
    sheet_note = ""
    if _use_table_mode():
        sheet_note = """
SPREADSHEET / EXCEL (critical):
- empty_sheet_or_document: true ONLY if image 2 has zero data rows (no numbered rows with cell text). Blank cells BELOW the last data row are NOT an empty document.
- scroll_bar_at_end: true ONLY if the vertical scrollbar thumb is at the absolute bottom AND no more data rows exist below. If unsure, prefer false.
- frames_identical: true ONLY if the same row numbers occupy the same positions (no scroll occurred).
"""
    prompt = f"""
Compare two screenshots in order: image 1 = before scroll, image 2 = after scroll.

Do NOT extract records or return bounding boxes.

User goal (context only): {goal}
{sheet_note}

Decide stop/continue cues from the MAIN scrollable content (list/table/document):
- frames_identical: true only if the scroll position did NOT meaningfully change (same rows visible in the same positions; a scroll attempt had no effect). Ignore minor UI flicker, clocks, or loading spinners.
- scroll_bar_at_end: true if the scrollbar (or clear end-of-list UI) shows there is no more content below/after in the primary pane. If unsure, prefer false.
- has_more_scrollable_content: false when you are confident there is nothing left to scroll in that pane.
- empty_sheet_or_document: true if image 2 shows NO data rows/records in the primary pane — only headers, blank grid, placeholder text, or chrome (no extractable rows). false if at least one data row exists (even if none match the user's filter).

When unsure about frames_identical or empty_sheet_or_document, prefer false (not identical / not empty).

Return STRICT JSON only:
{{
  "reasoning": "one short sentence",
  "visual_cues": {{
    "frames_identical": true or false,
    "scroll_bar_at_end": true or false,
    "has_more_scrollable_content": true or false,
    "empty_sheet_or_document": true or false
  }}
}}
"""
    return request_vlm_json(
        "VLM 1 (scroll check)",
        [prompt, previous, current],
        _parse_stop_cues_strict,
        failure_returns=None,
    )


def extract_records_for_screen(
    current: Image.Image,
    previous: Optional[Image.Image] = None,
) -> Optional[List[Dict]]:
    """Route to full-screen (tables) or two-frame diff (lists/cards)."""
    log_progress("Reading visible rows on this screen…")
    if _should_use_full_screen_extract():
        if previous is not None:
            log_debug("Table mode — reading all visible rows on screen (not diff-only).")
        return extract_visible_screen(current, label="VLM 2 (screen)")
    if previous is None:
        return extract_visible_screen(current, label="VLM 2 (first screen)")
    return extract_new_data(previous, current)


def extract_new_data(previous: Image.Image, current: Image.Image) -> Optional[List[Dict]]:
    """VLM 2 (diff): two-frame diff — NEW records in image 2 only (lists/cards; not used for tables)."""
    prompt = f"""
VLM 2 extraction only. Ignore user intent. No bounding boxes.
{_vlm2_table_focus_note()}{_vlm2_list_focus_note()}

Image 1 = before scroll. Image 2 = after scroll.

Extract ONLY NEW records in image 2 that are fully visible and legible per COMPLETE VISIBILITY & LEGIBILITY ONLY (below).
Skip half-visible or clipped cards/rows entirely — do not use cropped portions. Must be new vs image 1 and not in ALREADY PROCESSED:

ALREADY PROCESSED (do NOT return again):
{_processed_records_prompt_block()}

{_vlm2_structure_instructions()}

Return STRICT JSON only:

{{"scroll_focus_2d": [y, x], "items": [{{"record_type": "...", "fields": {{...}}, "text": "...", "summary": "..."}}]}}
scroll_focus_2d: on image 2 — normalized 0-1000 center of PRIMARY scroll pane for mouse wheel.
If nothing new: {{"scroll_focus_2d": [y, x], "items": []}}
"""

    return request_vlm_json(
        "VLM 2 (diff)",
        [prompt, previous, current],
        _parse_vlm2_items_strict_factory(current),
        failure_returns=None,
        config=_VLM2_EXTRACT_GENERATION_CONFIG,
    )


# =============================================================================
# RapidOCR — full-row Y snap or field-only cell (same row fingerprint, ±N bands)
# =============================================================================

_rapid_ocr_engine: Any = None
_rapid_ocr_load_logged = False


def _ocr_text_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _ocr_cell_match_score(record: Dict, joined: str) -> float:
    """
    Score by how many fingerprint cells appear in OCR row text (order-independent).
    Handles columns in different order than VLM 2 fields (e.g. ID before date on screen).
    """
    cells = _record_fingerprint_cell_values(record)
    if not cells:
        return 0.0
    ocr_key = _ocr_text_key(joined)
    if not ocr_key:
        return 0.0
    checked = 0
    hits = 0
    for v in cells:
        vk = _ocr_text_key(v)
        if len(vk) < 2:
            continue
        checked += 1
        if _ocr_text_has_value(ocr_key, v):
            hits += 1
    return (hits / checked) if checked else 0.0


def _ocr_fingerprint_match_score(
    joined: str,
    row_fingerprint: str,
    *,
    record: Optional[Dict] = None,
) -> float:
    scores: List[float] = []
    if record is not None:
        cell_score = _ocr_cell_match_score(record, joined)
        if cell_score > 0:
            scores.append(cell_score)
    fp_key = _ocr_text_key(row_fingerprint)
    tk = _ocr_text_key(joined)
    if fp_key and tk:
        if fp_key in tk:
            scores.append(1.0)
        elif len(tk) >= 14 and tk in fp_key:
            scores.append(min(1.0, len(tk) / len(fp_key) + 0.08))
        else:
            short, long = (fp_key, tk) if len(fp_key) <= len(tk) else (tk, fp_key)
            if len(short) >= 10 and short in long:
                scores.append(min(1.0, len(short) / len(long) + 0.1))
            else:
                scores.append(SequenceMatcher(None, fp_key, tk).ratio())
    return max(scores) if scores else 0.0


def _ocr_line_looks_like_console_noise(text: str) -> bool:
    """Terminal/log text OCR'd from the screenshot — not a table row."""
    lower = (text or "").lower()
    return (
        "[system]" in lower
        or "startup hint" in lower
        or "deduplicat" in lower
        or "pre-filter" in lower
    )


def _ocr_row_confirms_record(record: Dict, ocr_row_text: str) -> bool:
    """Loose check: most fingerprint cells present (OCR often drops one column)."""
    if _ocr_line_looks_like_console_noise(ocr_row_text):
        return False
    ocr_key = _ocr_text_key(ocr_row_text)
    if not ocr_key:
        return False

    vals = _record_cell_values(record)
    if not vals:
        return True

    misses = 0
    checked = 0
    for v in vals:
        if len(v) < 2:
            continue
        checked += 1
        vk = _ocr_text_key(v)
        if vk and (vk in ocr_key or v in ocr_row_text):
            continue
        misses += 1

    if checked == 0:
        return True
    allow_miss = 1 if checked <= 4 else max(1, checked // 5)
    return misses <= allow_miss


def _get_rapid_ocr_engine():
    global _rapid_ocr_engine, _rapid_ocr_load_logged
    if _rapid_ocr_engine is not None:
        return _rapid_ocr_engine
    from rapidocr_onnxruntime import RapidOCR

    if not _rapid_ocr_load_logged:
        _rapid_ocr_load_logged = True
        log_debug("Loading RapidOCR (CPU, one-time)…")
    _rapid_ocr_engine = RapidOCR()
    return _rapid_ocr_engine


def _rapid_ocr_content_crop(img: Image.Image) -> Tuple[Image.Image, int, int]:
    w, h = img.size
    return img.crop((int(w * 0.02), int(h * 0.06), int(w * 0.995), int(h * 0.99))), int(w * 0.02), int(h * 0.06)


def _rapid_ocr_words_from_image(
    crop: Image.Image,
    offset_x: int,
    offset_y: int,
    *,
    coord_scale: float = 1.0,
) -> List[Dict]:
    import numpy as np

    engine = _get_rapid_ocr_engine()
    arr = np.array(crop.convert("RGB"))
    out = engine(arr)
    raw = out[0] if isinstance(out, tuple) else out
    if not raw:
        return []

    words: List[Dict] = []
    inv = coord_scale if coord_scale > 0 else 1.0
    for item in raw:
        if not item or len(item) < 2:
            continue
        box_pts, text = item[0], str(item[1] or "").strip()
        if not text:
            continue
        try:
            conf = float(item[2]) if len(item) > 2 else 1.0
        except (TypeError, ValueError):
            conf = 1.0
        if conf < RAPID_OCR_MIN_CONFIDENCE:
            continue
        xs = [float(p[0]) for p in box_pts]
        ys = [float(p[1]) for p in box_pts]
        words.append(
            {
                "left": int(min(xs) / inv) + offset_x,
                "top": int(min(ys) / inv) + offset_y,
                "right": int(max(xs) / inv) + offset_x,
                "bottom": int(max(ys) / inv) + offset_y,
                "text": text,
                "conf": conf,
            }
        )
    return words


def _rapid_ocr_collect_words_and_lines(
    screenshot: Image.Image,
) -> Tuple[List[Dict], List[Dict]]:
    crop, ox, oy = _rapid_ocr_content_crop(screenshot)
    scale = RAPID_OCR_UPSCALE if RAPID_OCR_UPSCALE > 1.0 else 1.0
    if scale > 1.0:
        crop = crop.resize(
            (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
    words = _rapid_ocr_words_from_image(crop, ox, oy, coord_scale=scale)
    return words, []


def _group_words_into_rows(words: List[Dict], y_tol: int = 14) -> List[List[Dict]]:
    if not words:
        return []
    sorted_w = sorted(words, key=lambda w: (w["top"], w["left"]))
    rows: List[List[Dict]] = []
    group: List[Dict] = []
    y_ref = sorted_w[0]["top"]
    for w in sorted_w:
        if abs(w["top"] - y_ref) <= y_tol:
            group.append(w)
        else:
            if group:
                rows.append(sorted(group, key=lambda x: x["left"]))
            group = [w]
            y_ref = w["top"]
    if group:
        rows.append(sorted(group, key=lambda x: x["left"]))
    return rows


def _record_row_fingerprint(record: Dict) -> str:
    """Full row text for OCR snap — all field values in stable order."""
    return _record_complete_fingerprint(record)


def _ocr_record_label(record: Dict) -> str:
    label = _record_row_fingerprint(record)
    if len(label) > 80:
        return label[:80] + "…"
    return label or "(empty row)"


def _log_ocr_fingerprint(message: str) -> None:
    """Per-row OCR fingerprint scores (magenta [VLM]); only when VERBOSE_LOGS."""
    log_verbose("VLM", message)


def _vlm_row_height_and_slots(
    vlm_top: int,
    vlm_bottom: int,
    img_h: int,
) -> Tuple[int, Dict[str, Tuple[int, int]]]:
    """Row height from VLM; slots for center + RAPID_OCR_ROW_WINDOW above/below."""
    row_h = max(vlm_bottom - vlm_top, 12)
    win = max(1, int(RAPID_OCR_ROW_WINDOW))
    slots: Dict[str, Tuple[int, int]] = {}
    for i in range(1, win + 1):
        slots[f"above{i}"] = (
            max(0, vlm_top - i * row_h),
            max(0, vlm_top - (i - 1) * row_h),
        )
    slots["center"] = (vlm_top, vlm_bottom)
    for i in range(1, win + 1):
        slots[f"below{i}"] = (
            min(img_h - 1, vlm_bottom + (i - 1) * row_h),
            min(img_h - 1, vlm_bottom + i * row_h),
        )
    return row_h, slots


def _ocr_search_rect(
    vlm_left: int,
    vlm_top: int,
    vlm_right: int,
    vlm_bottom: int,
    img_w: int,
    img_h: int,
    row_h: int,
    *,
    field_only: bool = False,
) -> Tuple[int, int, int, int]:
    win = max(1, int(RAPID_OCR_ROW_WINDOW))
    pad_x = 8
    if field_only:
        # Full table width for row fingerprint; VLM bbox is one column only.
        search_left = max(0, int(img_w * 0.02))
        search_right = min(img_w - 1, int(img_w * 0.995))
    else:
        search_left = max(0, vlm_left - pad_x)
        search_right = min(img_w - 1, vlm_right + pad_x)
    return (
        search_left,
        max(0, vlm_top - win * row_h),
        search_right,
        min(img_h - 1, vlm_bottom + win * row_h),
    )


def _slot_name_for_cy(cy: float, slots: Dict[str, Tuple[int, int]]) -> Optional[str]:
    for name, (lo, hi) in slots.items():
        if lo <= cy <= hi:
            return name
    return None


def _box_from_word_row(row_words: List[Dict]) -> Dict:
    return {
        "left": min(w["left"] for w in row_words),
        "top": min(w["top"] for w in row_words),
        "right": max(w["right"] for w in row_words),
        "bottom": max(w["bottom"] for w in row_words),
        "text": " ".join(w["text"] for w in row_words),
    }


def _pick_row_in_slots(
    words: List[Dict],
    row_fingerprint: str,
    *,
    slots: Dict[str, Tuple[int, int]],
    vlm_cy: float,
    min_score: float,
    must_include: Optional[List[str]] = None,
    record: Optional[Dict] = None,
) -> Tuple[Optional[str], Optional[Dict], List[Dict], float]:
    best_per_slot: Dict[str, Tuple[Dict, List[Dict], float]] = {}

    for row in _group_words_into_rows(words):
        row_box = _box_from_word_row(row)
        joined = row_box["text"]
        if _ocr_line_looks_like_console_noise(joined):
            continue
        cy = (row_box["top"] + row_box["bottom"]) / 2.0
        slot = _slot_name_for_cy(cy, slots)
        if slot is None:
            continue
        ocr_key = _ocr_text_key(joined)
        if must_include:
            if not all(
                len(_ocr_text_key(v)) < 2 or _ocr_text_has_value(ocr_key, v)
                for v in must_include
            ):
                continue
        score = _ocr_fingerprint_match_score(joined, row_fingerprint, record=record)
        if score < min_score:
            continue
        prev = best_per_slot.get(slot)
        if prev is None or score > prev[2]:
            best_per_slot[slot] = (row_box, row, score)

    if not best_per_slot:
        return None, None, [], 0.0

    def rank_key(item: Tuple[str, Tuple[Dict, List[Dict], float]]) -> Tuple:
        name, (row_box, _row_words, score) = item
        cy = (row_box["top"] + row_box["bottom"]) / 2.0
        center_bias = 0 if name == "center" else 1
        return (-score, center_bias, abs(cy - vlm_cy))

    slot_name, (row_box, row_words, hit_score) = min(best_per_slot.items(), key=rank_key)
    return slot_name, row_box, row_words, hit_score


def _words_in_column(
    words: List[Dict],
    left: int,
    right: int,
    *,
    pad: int = 12,
) -> List[Dict]:
    lo = left - pad
    hi = right + pad
    return [w for w in words if lo <= (w["left"] + w["right"]) / 2.0 <= hi]


def _record_field_target_value(record: Dict) -> Optional[str]:
    """Cell text for the attribute VLM 3 should box (field_only OCR)."""
    fields = record.get("fields")
    if not isinstance(fields, dict):
        fields = {}

    col = (box_target_attribute or "").strip()
    if not col and required_match_column:
        col = required_match_column.strip()
    if not col and prefilter_rule:
        col = (prefilter_rule.get("column") or "").strip()

    if col:
        val = _field_value_for_column(fields, col)
        if val:
            return val.strip()

    if required_match_column and required_match_value:
        cell = _field_value_for_column(fields, required_match_column)
        if cell and _normalize_match_value(cell) == _normalize_match_value(
            required_match_value
        ):
            return cell.strip()

    if prefilter_rule:
        pv = prefilter_rule.get("value")
        if pv is not None and str(pv).strip():
            pcol = (prefilter_rule.get("column") or "").strip()
            if pcol:
                cell = _field_value_for_column(fields, pcol)
                if cell:
                    return cell.strip()
            return str(pv).strip()

    return None


def _best_word_span_for_target(
    row_words: List[Dict],
    target_value: str,
    *,
    max_tokens: int = 8,
) -> Tuple[List[Dict], float]:
    if not row_words or not (target_value or "").strip():
        return [], 0.0
    sorted_w = sorted(row_words, key=lambda w: w["left"])
    n = len(sorted_w)
    best_words: List[Dict] = []
    best_score = 0.0
    cap = max(1, min(max_tokens, n))
    for i in range(n):
        for j in range(i, min(n, i + cap)):
            span = sorted_w[i : j + 1]
            joined = " ".join(w["text"] for w in span)
            score = _ocr_fingerprint_match_score(joined, target_value.strip())
            if score > best_score:
                best_score = score
                best_words = span
    return best_words, best_score


def _find_matched_ocr_row(
    screenshot: Image.Image,
    record: Dict,
    all_words: List[Dict],
    *,
    field_only: bool = False,
) -> Tuple[Optional[str], Optional[Dict], List[Dict], float, str]:
    """
    Complete row fingerprint in ±RAPID_OCR_ROW_WINDOW bands (same logic for full row
    and field-only; field mode searches full table width for fingerprint).
    """
    row_fingerprint = _record_row_fingerprint(record)
    if not row_fingerprint.strip():
        return None, None, [], 0.0, ""

    box = _coerce_box_2d(record.get("box_2d"))
    if not box:
        return None, None, [], 0.0, row_fingerprint

    vlm_left, vlm_top, vlm_right, vlm_bottom = box_2d_to_pixel_rect(box, screenshot)
    if vlm_right <= vlm_left or vlm_bottom <= vlm_top:
        return None, None, [], 0.0, row_fingerprint

    img_w, img_h = screenshot.size
    vlm_cy = (vlm_top + vlm_bottom) / 2.0
    row_h, slots = _vlm_row_height_and_slots(vlm_top, vlm_bottom, img_h)
    search_left, search_top, search_right, search_bottom = _ocr_search_rect(
        vlm_left,
        vlm_top,
        vlm_right,
        vlm_bottom,
        img_w,
        img_h,
        row_h,
        field_only=field_only,
    )

    def in_search(b: Dict) -> bool:
        cx = (b["left"] + b["right"]) / 2.0
        cy = (b["top"] + b["bottom"]) / 2.0
        return search_left <= cx <= search_right and search_top <= cy <= search_bottom

    search_words = [w for w in all_words if in_search(w)]

    if VERBOSE_LOGS:
        _log_ocr_fingerprint(
            f"Matching fingerprint «{_ocr_record_label(record)}» "
            f"(±{RAPID_OCR_ROW_WINDOW} rows, min score {RAPID_OCR_MIN_MATCH_SCORE:.2f})"
        )
        for row in _group_words_into_rows(search_words):
            row_box = _box_from_word_row(row)
            cy = (row_box["top"] + row_box["bottom"]) / 2.0
            slot = _slot_name_for_cy(cy, slots) or "out"
            joined = row_box["text"]
            score = _ocr_fingerprint_match_score(joined, row_fingerprint, record=record)
            if score >= RAPID_OCR_MIN_MATCH_SCORE:
                tag = "MATCH"
            elif score >= 0.35:
                tag = "weak"
            else:
                tag = "—"
            ocr_preview = joined[:64] + ("…" if len(joined) > 64 else "")
            _log_ocr_fingerprint(f"  [{slot}] {tag} score={score:.2f} «{ocr_preview}»")

    must_include = _record_ocr_must_include(record)
    slot_name, row_box, row_words, hit_score = _pick_row_in_slots(
        search_words,
        row_fingerprint,
        slots=slots,
        vlm_cy=vlm_cy,
        min_score=RAPID_OCR_MIN_MATCH_SCORE,
        must_include=must_include if must_include else None,
        record=record,
    )
    return slot_name, row_box, row_words, hit_score, row_fingerprint


def _box_from_vlm_size_and_row_cy(
    screenshot: Image.Image,
    vlm_left: int,
    vlm_top: int,
    vlm_right: int,
    vlm_bottom: int,
    row_cy: float,
) -> Optional[Tuple[int, int, int, int]]:
    """Keep VLM width and height; shift vertical center to OCR row."""
    img_w, img_h = screenshot.size
    vlm_h = vlm_bottom - vlm_top
    if vlm_h < 4 or vlm_right <= vlm_left:
        return None

    new_top = int(round(row_cy - vlm_h / 2.0))
    new_bottom = new_top + vlm_h
    if new_top < 0:
        new_top = 0
        new_bottom = vlm_h
    if new_bottom > img_h - 1:
        new_bottom = img_h - 1
        new_top = new_bottom - vlm_h
    if new_top < 0:
        return None

    left = max(0, min(vlm_left, img_w - 1))
    right = max(left + 1, min(vlm_right, img_w - 1))
    if new_bottom <= new_top:
        return None
    return left, new_top, right, new_bottom


def _snap_record_box_rapidocr(
    screenshot: Image.Image,
    record: Dict,
    all_words: List[Dict],
) -> Optional[List[float]]:
    """Match row fingerprint in ±N row bands; adjust top/bottom only (L/R from VLM)."""
    box = _coerce_box_2d(record.get("box_2d"))
    if not box:
        return None
    vlm_left, vlm_top, vlm_right, vlm_bottom = box_2d_to_pixel_rect(box, screenshot)

    slot_name, row_box, _row_words, hit_score, row_fingerprint = _find_matched_ocr_row(
        screenshot, record, all_words, field_only=False
    )
    if row_box is None:
        best_score = 0.0
        if row_fingerprint:
            box2 = _coerce_box_2d(record.get("box_2d"))
            if box2:
                vl, vt, vr, vb = box_2d_to_pixel_rect(box2, screenshot)
                img_w, img_h = screenshot.size
                row_h, _slots = _vlm_row_height_and_slots(vt, vb, img_h)
                sl, st, sr, sb = _ocr_search_rect(
                    vl, vt, vr, vb, img_w, img_h, row_h, field_only=False
                )

                def in_search(b: Dict) -> bool:
                    cx = (b["left"] + b["right"]) / 2.0
                    cy = (b["top"] + b["bottom"]) / 2.0
                    return sl <= cx <= sr and st <= cy <= sb

                for row in _group_words_into_rows([w for w in all_words if in_search(w)]):
                    joined = _box_from_word_row(row)["text"]
                    best_score = max(
                        best_score,
                        _ocr_fingerprint_match_score(joined, row_fingerprint, record=record),
                    )
        _log_ocr_fingerprint(
            f"  → no row matched (best {best_score:.2f}) — keeping VLM 3 top/bottom"
        )
        return None

    row_cy = (row_box["top"] + row_box["bottom"]) / 2.0
    rect = _box_from_vlm_size_and_row_cy(
        screenshot, vlm_left, vlm_top, vlm_right, vlm_bottom, row_cy
    )
    if rect is None:
        _log_ocr_fingerprint("  → Y-shift failed — keeping VLM 3 box")
        return None
    left, top, right, bottom = rect
    _log_ocr_fingerprint(
        f"  → ACCEPT slot={slot_name} score={hit_score:.2f}; "
        f"top {vlm_top}→{top}, bottom {vlm_bottom}→{bottom} (L/R from VLM)"
    )
    return pixel_rect_to_box_2d(left, top, right, bottom, screenshot)


def _snap_record_box_rapidocr_field_only(
    screenshot: Image.Image,
    record: Dict,
    all_words: List[Dict],
) -> Optional[List[float]]:
    """
    Same complete-row fingerprint as full-record mode (±N bands, full table width).
    Box only the target field: L/R from VLM; top/bottom from OCR when field match is confident.
    """
    box = _coerce_box_2d(record.get("box_2d"))
    if not box:
        return None
    vlm_left, vlm_top, vlm_right, vlm_bottom = box_2d_to_pixel_rect(box, screenshot)

    slot_name, row_box, row_words, hit_score, row_fingerprint = _find_matched_ocr_row(
        screenshot, record, all_words, field_only=True
    )
    if row_box is None or not row_words:
        best_score = 0.0
        if row_fingerprint:
            box2 = _coerce_box_2d(record.get("box_2d"))
            if box2:
                vl, vt, vr, vb = box_2d_to_pixel_rect(box2, screenshot)
                img_w, img_h = screenshot.size
                row_h, _slots = _vlm_row_height_and_slots(vt, vb, img_h)
                sl, st, sr, sb = _ocr_search_rect(
                    vl, vt, vr, vb, img_w, img_h, row_h, field_only=True
                )

                def in_search(b: Dict) -> bool:
                    cx = (b["left"] + b["right"]) / 2.0
                    cy = (b["top"] + b["bottom"]) / 2.0
                    return sl <= cx <= sr and st <= cy <= sb

                for row in _group_words_into_rows([w for w in all_words if in_search(w)]):
                    joined = _box_from_word_row(row)["text"]
                    best_score = max(
                        best_score,
                        _ocr_fingerprint_match_score(joined, row_fingerprint, record=record),
                    )
        _log_ocr_fingerprint(
            f"  → no row matched (best {best_score:.2f}) — keeping VLM 3 field box"
        )
        return None

    target_value = _record_field_target_value(record)
    attr = box_target_attribute or required_match_column or "(field)"
    if not target_value:
        _log_ocr_fingerprint(
            f"  → row slot={slot_name} but no target value for «{attr}» — keeping VLM 3"
        )
        return None

    left, right = vlm_left, vlm_right
    top, bottom = vlm_top, vlm_bottom

    col_words = _words_in_column(row_words, vlm_left, vlm_right)
    field_words, field_score = _best_word_span_for_target(col_words, target_value)

    if field_words and field_score >= RAPID_OCR_MIN_MATCH_SCORE:
        top = min(w["top"] for w in field_words)
        bottom = max(w["bottom"] for w in field_words)
        img_h = screenshot.size[1]
        top = max(0, top - 2)
        bottom = min(img_h - 1, bottom + 2)
        if bottom <= top:
            top, bottom = vlm_top, vlm_bottom
        else:
            _log_ocr_fingerprint(
                f"  → ACCEPT slot={slot_name} row={hit_score:.2f} "
                f"field «{target_value[:48]}» OCR={field_score:.2f}; "
                f"top {vlm_top}→{top}, bottom {vlm_bottom}→{bottom} (L/R from VLM)"
            )
    else:
        _log_ocr_fingerprint(
            f"  → row slot={slot_name} score={hit_score:.2f}; "
            f"field «{target_value[:48]}» OCR={field_score:.2f} — "
            f"keeping VLM top/bottom (L/R from VLM)"
        )

    if right <= left or bottom <= top:
        return None
    return pixel_rect_to_box_2d(left, top, right, bottom, screenshot)


def _box_2d_tuple_key(box: Optional[List[float]]) -> Optional[Tuple[float, float, float, float]]:
    b = _coerce_box_2d(box)
    if not b:
        return None
    return tuple(round(v, 1) for v in b)


def _revert_duplicate_ocr_boxes(
    records: List[Dict],
    vlm_boxes: List[Optional[List[float]]],
) -> int:
    seen: Dict[Tuple[float, float, float, float], int] = {}
    fixed = 0
    for i, rec in enumerate(records):
        key = _box_2d_tuple_key(rec.get("box_2d"))
        if key is None:
            continue
        if key in seen:
            vlm = vlm_boxes[i] if i < len(vlm_boxes) else None
            if vlm:
                rec["box_2d"] = vlm
                fixed += 1
        else:
            seen[key] = i
    return fixed


def _refine_records_with_rapidocr(
    screenshot: Image.Image,
    records: List[Dict],
) -> List[Dict]:
    """One OCR pass per screen; refine table boxes (full row Y or field-only cell)."""
    if not TABLE_USE_RAPID_OCR_REFINE or not records:
        return records
    if not _use_table_mode(records):
        return records

    log_progress("Refining bounding boxes")

    field_mode = box_target_scope == "field_only"

    try:
        all_words, _lines = _rapid_ocr_collect_words_and_lines(screenshot)
    except Exception as exc:
        log_debug(f"RapidOCR skipped — using VLM 3 boxes only ({exc}).")
        return records

    if not all_words:
        log_debug("RapidOCR found no text — keeping VLM 3 boxes.")
        return records

    mode_label = "field cell" if field_mode else "row Y"
    log_debug(
        f"RapidOCR ({mode_label}): {len(all_words)} word(s) "
        f"(±{RAPID_OCR_ROW_WINDOW} row window).",
    )
    _log_ocr_fingerprint(
        f"── Fingerprint pass ({mode_label}): {len(records)} row(s) on this screen ──"
    )
    snap_fn = (
        _snap_record_box_rapidocr_field_only
        if field_mode
        else _snap_record_box_rapidocr
    )
    refined = 0
    out: List[Dict] = []
    vlm_boxes: List[Optional[List[float]]] = []

    for rec in records:
        vlm_box = _coerce_box_2d(rec.get("box_2d"))
        rec = dict(rec)
        snapped = snap_fn(screenshot, rec, all_words)
        if snapped:
            rec["box_2d"] = snapped
            rec = normalize_record(rec) or rec
            refined += 1
        elif vlm_box:
            rec["box_2d"] = vlm_box
        vlm_boxes.append(vlm_box)
        out.append(rec)

    dup_fixed = _revert_duplicate_ocr_boxes(out, vlm_boxes)
    if dup_fixed:
        log_debug(f"RapidOCR: reverted {dup_fixed} duplicate box(es) to VLM 3.")

    if refined:
        log_debug(
            f"RapidOCR: aligned {refined}/{len(records)} "
            f"{'field box(es)' if field_mode else 'row(s)'}; "
            f"others kept VLM 3 coordinates.",
        )
    else:
        _log_ocr_fingerprint("── No fingerprints matched on this screen ──")
        log_debug("RapidOCR: no row fingerprint matches — all boxes kept from VLM 3.")
    return out


# =============================================================================
# VLM 3 — box_2d only (candidates filtered upstream; localize, do not re-filter)
# =============================================================================

_VLM3_COORDINATE_CONTRACT = """
COORDINATE CONTRACT (violations = wrong output — follow exactly):
- Coordinate system: full CURRENT screenshot only. box_2d = [ymin, xmin, ymax, xmax] integers 0–1000 (normalized).
- ymin < ymax and xmin < xmax always. Never swap or invert edges.
- Never return fractional values, percentages with %, pixel counts, or arrays longer than 4.
- Never guess coordinates from memory of similar UIs — only from THIS image.
- If you cannot point to the exact on-screen pixels for the target, return NO box for that index (omit it from matches).
- Before writing each box: mentally verify the COMPLETE_ROW_FINGERPRINT (all FINGERPRINT_CELL_VALUES) sits INSIDE [ymin..ymax] and [xmin.. xmax].
"""

_VLM3_LOCALIZE_ONLY = """
LOCALIZATION ONLY — every index in CANDIDATES already matched the user's query (filtered upstream).
FORBIDDEN: re-judging filters, rewriting text/fields, returning reasoning outside JSON, or skipping indices for semantic reasons.

Your ONLY task: map each candidate index → box_2d on the CURRENT screenshot.

MANDATORY WORKFLOW (per index):
1) Read COMPLETE_ROW_FINGERPRINT and FINGERPRINT_CELL_VALUES for that index — this is the FULL row identity (not one keyword).
2) Find the ONE horizontal band (table) or card (list) where ALL fingerprint cell values appear together on screen.
3) Do NOT box a row if only some values match (e.g. same Sentiment but wrong Name/ID) — partial match = wrong row.
4) Draw the tightest axis-aligned box around that band/card per BOX TARGET HINT.
5) Self-check: every string in FINGERPRINT_CELL_VALUES must fall inside your box. If any value is outside, FIX or omit the index.

OMIT a box ONLY when:
- The candidate is not visible on this screenshot, OR
- VISIBILITY rules fail (clipped / unreadable), OR
- Anchors cannot be found together without guessing.

NEVER omit because you think the row "should not match" the user — that decision is already final.
"""

_VLM3_VISIBILITY_RULE = _STRICT_VISIBILITY_LEGIBILITY_RULE

_VLM3_STRICT_RULES = """
STRICT ALIGNMENT — ZERO TOLERANCE FOR ROW DRIFT OR HALLUCINATED BOXES:
- Return ONLY indices present in CANDIDATES. No extra indices. No duplicate indices.
- Output ONLY valid JSON with "matches" — no prose, no markdown outside JSON.
- FINGERPRINT-FIRST (non-negotiable): use COMPLETE_ROW_FINGERPRINT / FINGERPRINT_CELL_VALUES as the whole-row identity. Never localize from one cell, one keyword, or PRIMARY_ANCHOR alone.
- OFF-BY-ONE IS A FAILURE: if fingerprint values are on row N, your ymin/ymax MUST be row N — not N-1 (above) and not N+1 (below). Compare neighboring rows; pick the band where ALL fingerprint cell values co-occur.
- One candidate → one box. Do not merge two rows/cards into one box. Do not box the whole table/list.
- Box must tightly hug visible content (cells/card body). Do not include header bars, toolbars, or blank margin unless it is part of the same card.
- If only part of the record is visible, return NO box for that index.
- BOX TARGET HINT controls SIZE only (whole row vs single field), never whether to include the index.
"""

_VLM3_BOX_SCOPE_INTENT = """
BOX SIZE vs USER INTENT (read USER MESSAGE + USER FILTER + BOX TARGET SCOPE below).
Do NOT hardcode any website, app, or column name — infer from what the user asked for.

FIELD-ONLY scope — box ONLY the requested attribute:
- User wants a specific piece of information per item (name, title, price, ID, handle, email, date, rating, URL, label text, one column value, etc.).
- Signals: "get/list/show/extract/count … [attribute]", "only the X", "X of each", "names of", "titles of", quantity + single noun (e.g. "15 names", "8 prices") without asking for full records/rows/cards.
- Draw the TIGHTEST box around that attribute's visible text (one cell, one line, one label block) — NOT the full card, NOT the full table row, NOT images/chrome around it.
- Locate the row/card using the COMPLETE fingerprint first; then box only the target attribute cell.
- Card/list UI: box only the text region of that attribute, not thumbnails, buttons, or padding.

FULL-RECORD scope — box the COMPLETE unit:
- User wants records, rows, entries, items, results, data, lines, cards, or whole units.
- Signals: "get N records/rows/entries", "each record", "all data", "full row", "whole card", filters across multiple fields without isolating one deliverable attribute.
- Table: one horizontal band = entire data row (all cells). Card/list: entire card/list-item boundary.

If scope is unclear: multi-field filter or "record/row/data" → FULL-RECORD; single named deliverable attribute → FIELD-ONLY.
"""

_VLM3_TABLE_ROW_RULES = """
TABLE / SPREADSHEET — HARD ROW BAND RULES (most errors are off-by-one rows):
- ONE data row → ONE box_2d. Row height ≈ one text line band, NOT two stacked rows, NOT the full grid.
- Locate the row using COMPLETE_ROW_FINGERPRINT: ALL strings in FINGERPRINT_CELL_VALUES must lie on the SAME horizontal row before you draw ymin/ymax.
- Do not pick a row because one value matches (e.g. «Neutral» alone) — the entire fingerprint must match on one band.
- ymin: top pixel of the topmost cell TEXT in that row (not the grey grid line above, not the row-number gutter, not column headers).
- ymax: bottom pixel of the bottommost cell TEXT in that row (not the grid line below, not the next row).
- xmin: left edge of the leftmost data cell; xmax: right edge of the rightmost data cell in that row (exclude far-left row-index column).
- FORBIDDEN ymin anchors: header row, previous row bottom edge, scrollbar, frozen pane divider, empty grid padding.
- Similar adjacent rows: disambiguate by matching the FULL fingerprint on one band — never box a neighbor "because it looks close".
- If two rows share one value (same Sentiment, same product name), you MUST still match every value in FINGERPRINT_CELL_VALUES on that band.
- If the full fingerprint is not visible on this screenshot, omit the index — do not guess from a subset of cells.
"""

_VLM3_TABLE_FIELD_ONLY_RULES = """
TABLE — FIELD-ONLY BOX (BOX TARGET SCOPE = field_only):
- Do NOT draw a full-row band. Box ONLY the cell (or merged cell region) that contains the TARGET ATTRIBUTE value.
- Row disambiguation: locate the correct row via the COMPLETE fingerprint, then shrink the box to the target column only.
- xmin/xmax = target attribute cell; ymin/ymax = that cell's text only (after row is found via full fingerprint).
"""

_VLM3_LIST_FIELD_ONLY_RULES = """
LIST / CARD — FIELD-ONLY BOX (BOX TARGET SCOPE = field_only):
- Box ONLY the visible text (or control) for the requested attribute — e.g. title line, name label, price, handle — not the full card.
- Exclude images, avatars, buttons, menus, and blank card padding from the box unless they are the attribute itself.
"""


def _coerce_box_2d(raw) -> Optional[List[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return [float(v) for v in raw]
    except (TypeError, ValueError):
        return None


def _compact_candidates_for_vlm3(candidates: List[Dict]) -> List[Dict]:
    table_mode = _use_table_mode(candidates)
    compact: List[Dict] = []
    for i, c in enumerate(candidates):
        entry: Dict = {
            "index": i,
            "EXACT_TEXT_TO_LOCATE": c.get("text", ""),
        }
        if c.get("record_type"):
            entry["record_type"] = c["record_type"]
        fields = c.get("fields")
        if isinstance(fields, dict) and fields:
            entry["fields"] = fields
            fingerprint = _record_complete_fingerprint(c)
            cells = _record_fingerprint_cell_values(c)
            if fingerprint:
                entry["COMPLETE_ROW_FINGERPRINT"] = fingerprint
            if cells:
                entry["FINGERPRINT_CELL_VALUES"] = cells
                entry["ANCHOR_CELL_VALUES"] = cells
                entry["MUST_MATCH_ON_SAME_ROW"] = cells
        if box_target_scope == "field_only" and box_target_attribute:
            entry["TARGET_ATTRIBUTE"] = box_target_attribute
        compact.append(entry)
    return compact


def _box_vertical_span(box_2d: List[float]) -> float:
    ymin, _, ymax, _ = box_2d
    return max(0.0, float(ymax) - float(ymin))


def _reject_implausible_table_boxes(
    candidates: List[Dict],
    matches: List[Dict],
) -> List[Dict]:
    """
    Drop VLM 3 boxes that are likely whole-table or multi-row bands (common table failure).
    """
    if box_target_scope == "field_only":
        return matches
    if not _use_table_mode(candidates):
        return matches

    spans: List[float] = []
    for m in matches:
        box = _coerce_box_2d(m.get("box_2d"))
        if box:
            spans.append(_box_vertical_span(box))

    if not spans:
        return matches

    median_span = sorted(spans)[len(spans) // 2]
    max_row_span = max(median_span * 2.8, 55.0)
    min_row_span = 4.0

    kept: List[Dict] = []
    dropped = 0
    for m in matches:
        box = _coerce_box_2d(m.get("box_2d"))
        if not box:
            continue
        span = _box_vertical_span(box)
        if span > max_row_span or span < min_row_span:
            dropped += 1
            continue
        kept.append(m)

    if dropped:
        log_event(
            "SYS",
            f"Rejected {dropped} table box(es) with implausible row height (off-by-row guard).",
        )
    return kept


def _salvage_vlm3_matches_from_text(text: str) -> List[Dict]:
    """Recover complete match objects from truncated VLM 3 JSON (output cut mid-array)."""
    t = text.strip().replace("```json", "").replace("```", "").strip()
    matches: List[Dict] = []
    key = '"matches"'
    ki = t.find(key)
    if ki < 0:
        return matches
    arr_start = t.find("[", ki + len(key))
    if arr_start < 0:
        return matches

    decoder = json.JSONDecoder()
    pos = arr_start + 1
    while pos < len(t):
        while pos < len(t) and t[pos] in " \t\n\r,":
            pos += 1
        if pos >= len(t) or t[pos] == "]":
            break
        try:
            obj, end = decoder.raw_decode(t, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and obj.get("index") is not None and _coerce_box_2d(
            obj.get("box_2d")
        ):
            matches.append(obj)
        pos = end
    return matches


def _parse_vlm3_matches_strict(text: str) -> List[Dict]:
    """Strict JSON for VLM 3; salvages truncated arrays; raises if nothing usable."""
    t = text.strip().replace("```json", "").replace("```", "").strip()
    if not t:
        raise ValueError("empty response body")
    data: Optional[Dict] = None
    try:
        parsed = json.loads(t)
        if isinstance(parsed, dict):
            data = parsed
    except json.JSONDecodeError:
        salvaged = _salvage_vlm3_matches_from_text(t)
        if salvaged:
            data = {"matches": salvaged}
            log_debug(
                f"VLM 3 JSON repair: salvaged {len(salvaged)} box(es) from truncated response.",
            )
        if data is None:
            raise
    if data is None or not isinstance(data, dict):
        raise ValueError("expected JSON object")
    matches = data.get("matches")
    if not isinstance(matches, list):
        raise ValueError("matches must be a list")
    return [m for m in matches if isinstance(m, dict)]


def _parse_vlm3_matches(text: str) -> List[Dict]:
    t = text.strip().replace("```json", "").replace("```", "").strip()
    if not t:
        return []
    try:
        data = json.loads(t)
    except Exception:
        return []
    matches = data.get("matches")
    if isinstance(matches, list):
        return [m for m in matches if isinstance(m, dict)]
    return []


def _merge_vlm3_boxes(candidates: List[Dict], matches: List[Dict]) -> List[Dict]:
    """Attach box_2d from VLM 2 onto VLM 1 records — do not let VLM 2 rewrite text structure."""
    merged: List[Dict] = []
    for m in matches:
        box = _coerce_box_2d(m.get("box_2d"))
        if not box:
            continue
        idx = m.get("index")
        if idx is None or not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
            continue
        rec = dict(candidates[idx])
        rec["box_2d"] = box
        normalized = normalize_record(rec)
        if normalized:
            merged.append(normalized)
    return merged


def _vlm3_box_target_hint() -> str:
    """Sizing hint for VLM 3 — field-only vs full record from startup + message (not filter logic)."""
    parts = [_VLM3_BOX_SCOPE_INTENT.strip(), ""]
    msg = user_message.strip()
    filt = user_filter.strip()
    if msg:
        parts.append(f"USER MESSAGE: {msg}")
    if filt and filt != msg:
        parts.append(f"USER FILTER: {filt}")
    if box_target_scope == "field_only":
        attr = box_target_attribute or "(infer from message — the attribute user wants highlighted)"
        parts.append(
            f"BOX TARGET SCOPE (startup): field_only — mark ONLY «{attr}» per candidate, "
            "not the full row/card."
        )
    elif box_target_scope == "full_record":
        parts.append(
            "BOX TARGET SCOPE (startup): full_record — mark the COMPLETE row/card/entry per candidate."
        )
    else:
        parts.append(
            "BOX TARGET SCOPE (startup): not set — infer FIELD-ONLY vs FULL-RECORD from USER MESSAGE above."
        )
    return "\n".join(parts)


def filter_desired_records_with_bbox(
    screenshot: Image.Image,
    new_records_from_vlm2: List[Dict],
) -> Optional[List[Dict]]:
    """
    VLM 3 localize filtered candidates (draw box_2d only).
    Batches large candidate lists so every row is sent (no tail truncation).
    Index in each response maps to the same index within that batch's candidates.
    """
    candidates = normalize_items(new_records_from_vlm2)
    if not candidates:
        return []

    batches = _chunk_records_by_json_builder(
        candidates,
        _compact_candidates_for_vlm3,
        VLM2_CANDIDATES_MAX_BLOB_CHARS,
    )
    if len(batches) > 1:
        log_debug(
            f"VLM 3: {len(candidates)} candidate(s) in {len(batches)} batch(es) "
            f"(max {VLM2_CANDIDATES_MAX_BLOB_CHARS} chars each, no truncation).",
        )

    table_mode = _use_table_mode(candidates)
    field_only = box_target_scope == "field_only"
    if table_mode:
        table_rules = (
            _VLM3_TABLE_FIELD_ONLY_RULES if field_only else _VLM3_TABLE_ROW_RULES
        )
    else:
        table_rules = _VLM3_LIST_FIELD_ONLY_RULES if field_only else ""

    box_target_hint = _vlm3_box_target_hint()

    if table_mode:
        if field_only:
            anchor_hint = (
                "TABLE field-only: find the row via COMPLETE_ROW_FINGERPRINT (all "
                "FINGERPRINT_CELL_VALUES), then box ONLY the TARGET ATTRIBUTE cell."
            )
        else:
            anchor_hint = (
                "TABLE full row: match COMPLETE_ROW_FINGERPRINT on ONE horizontal band — "
                "every FINGERPRINT_CELL_VALUE must co-occur; then box that full row."
            )
    elif field_only:
        anchor_hint = (
            "LIST field-only: locate the card via COMPLETE_ROW_FINGERPRINT, then box only "
            "TARGET_ATTRIBUTE."
        )
    else:
        anchor_hint = (
            "LIST full card: match COMPLETE_ROW_FINGERPRINT on one card — not a neighbor."
        )

    prompt_prefix = f"""
VLM 3: STRICT LOCALIZATION — bounding boxes ONLY.
Text and filters are FINAL from upstream. Do NOT return text, fields, summary, or filter decisions.

FILTERED: Return box_2d only when the COMPLETE_ROW_FINGERPRINT is visible on one band. Omit if you cannot match all fingerprint cell values together.

{_VLM3_COORDINATE_CONTRACT}

{_VLM3_STRICT_RULES}
{table_rules}

{_VLM3_VISIBILITY_RULE}

{_VLM3_LOCALIZE_ONLY}

BOX TARGET / SCOPE (sizing only — never for include/exclude):
{box_target_hint}

CANDIDATES — {anchor_hint}:
"""

    prompt_suffix = """
FINAL CHECK before JSON: every FINGERPRINT_CELL_VALUE for that index must lie inside the box on one row/card; partial keyword match is wrong; FIELD-ONLY boxes must NOT wrap full row/card; FULL-RECORD table boxes must be single-row height.
STRICT JSON only — no other keys:
{"matches": [{"index": 0, "box_2d": [ymin, xmin, ymax, xmax]}]}
"""

    log_progress("Locating matching rows on screen…")

    all_refined: List[Dict] = []
    for batch_idx, batch_candidates in enumerate(batches):
        blob = json.dumps(
            _compact_candidates_for_vlm3(batch_candidates),
            ensure_ascii=False,
        )
        prompt = prompt_prefix + blob + prompt_suffix
        label = (
            "VLM 3 (bbox)"
            if len(batches) == 1
            else f"VLM 3 (bbox) ({batch_idx + 1}/{len(batches)})"
        )

        def _parse_and_merge(
            raw: str,
            _batch=batch_candidates,
        ) -> List[Dict]:
            matches = _parse_vlm3_matches_strict(raw)
            matches = _reject_implausible_table_boxes(_batch, matches)
            return _merge_vlm3_boxes(_batch, matches)

        result = request_vlm_json(
            label,
            [prompt, screenshot],
            _parse_and_merge,
            failure_returns=None,
            config=_VLM3_BBOX_GENERATION_CONFIG,
        )
        if result is None:
            return None
        all_refined.extend(result)

    if all_refined:
        log_progress("Reading box coordinates for matched rows…")
    refined = _refine_records_with_rapidocr(screenshot, all_refined)
    if TABLE_OCR_STRICT_BOX_VERIFY:
        return _filter_records_whose_boxes_match_fingerprint(screenshot, refined)
    return refined


def _ocr_row_text_near_box(
    screenshot: Image.Image,
    record: Dict,
    all_words: List[Dict],
) -> str:
    """OCR text on the horizontal band around record's box_2d (full table width)."""
    box = _coerce_box_2d(record.get("box_2d"))
    if not box:
        return ""
    left, top, right, bottom = box_2d_to_pixel_rect(box, screenshot)
    img_w, img_h = screenshot.size
    row_h = max(bottom - top, 12)
    win = max(1, int(RAPID_OCR_ROW_WINDOW))
    search_left = max(0, int(img_w * 0.02))
    search_right = min(img_w - 1, int(img_w * 0.995))
    search_top = max(0, top - win * row_h)
    search_bottom = min(img_h - 1, bottom + win * row_h)
    vlm_cy = (top + bottom) / 2.0

    def in_band(w: Dict) -> bool:
        cx = (w["left"] + w["right"]) / 2.0
        cy = (w["top"] + w["bottom"]) / 2.0
        return (
            search_left <= cx <= search_right
            and search_top <= cy <= search_bottom
        )

    rows = _group_words_into_rows([w for w in all_words if in_band(w)])
    if not rows:
        return ""
    best_text = ""
    best_dist = 1e9
    for row in rows:
        row_box = _box_from_word_row(row)
        text = row_box["text"]
        if _ocr_line_looks_like_console_noise(text):
            continue
        cy = (row_box["top"] + row_box["bottom"]) / 2.0
        dist = abs(cy - vlm_cy)
        if dist < best_dist:
            best_dist = dist
            best_text = text
    return best_text


def _filter_records_whose_boxes_match_fingerprint(
    screenshot: Image.Image,
    records: List[Dict],
) -> List[Dict]:
    """Drop boxes when OCR band text does not match the complete row fingerprint."""
    if not records:
        return records
    fp_rows = [r for r in records if _record_fingerprint_cell_values(r)]
    if not fp_rows:
        return records
    try:
        all_words, _lines = _rapid_ocr_collect_words_and_lines(screenshot)
    except Exception as exc:
        log_debug(f"Box fingerprint check skipped ({exc}).")
        return records

    kept: List[Dict] = []
    dropped = 0
    for rec in records:
        if not _record_fingerprint_cell_values(rec):
            kept.append(rec)
            continue
        band_text = _ocr_row_text_near_box(screenshot, rec, all_words)
        if band_text and _ocr_row_confirms_record(rec, band_text):
            kept.append(rec)
            continue
        snapped = _snap_record_box_rapidocr(screenshot, rec, all_words)
        if snapped:
            rec = normalize_record({**rec, "box_2d": snapped}) or rec
            band_text = _ocr_row_text_near_box(screenshot, rec, all_words)
            if band_text and _ocr_row_confirms_record(rec, band_text):
                log_debug(
                    f"Box corrected via OCR snap — «{_ocr_record_label(rec)}»"
                )
                kept.append(rec)
                continue
        dropped += 1
        log_debug(
            f"Box rejected — OCR band does not match full fingerprint "
            f"«{_ocr_record_label(rec)}» (band «{band_text[:48]}»)."
        )
    if dropped:
        log_event(
            "SYS",
            f"Dropped {dropped} misplaced box(es) — on-screen row ≠ complete fingerprint.",
        )
    return kept


# =============================================================================
# Saving results — dedupe (whole-row fingerprint), target_count cap, trace + annotated PNG
# =============================================================================


def _set_last_screen_saved(records: List[Dict]) -> None:
    """
    Push this step's saved rows onto rolling dedupe memory (last DEDUPE_LAST_N_SCREENS steps).
    Empty steps are not stored — older steps stay in memory until they age out.
    """
    global recent_screen_dedupe
    if not records:
        if VERBOSE_LOGS:
            log_debug(
                "Dedupe memory unchanged — 0 rows saved this step "
                f"({len(recent_screen_dedupe)}/{DEDUPE_LAST_N_SCREENS} prior step(s) still active).",
            )
        return

    screen_fps: Set[str] = set()
    screen_ids: Set[str] = set()
    for rec in records:
        fp = record_fingerprint(rec)
        if fp:
            screen_fps.add(fp)
        rid = _record_stable_row_id(rec)
        if rid:
            screen_ids.add(rid)

    recent_screen_dedupe.append(
        {"fingerprints": screen_fps, "row_ids": screen_ids},
    )
    if VERBOSE_LOGS:
        union_fps = _union_recent_dedupe_fingerprints()
        union_ids = _union_recent_dedupe_row_ids()
        log_debug(
            f"Dedupe memory: +{len(records)} row(s) this step "
            f"({len(screen_fps)} fp, {len(screen_ids)} id) — "
            f"{len(recent_screen_dedupe)}/{DEDUPE_LAST_N_SCREENS} step(s), "
            f"{len(union_fps)} fingerprint(s) and {len(union_ids)} id(s) active for skip.",
        )


def merge_items_into_records(
    items: List[Dict],
    max_new_to_append: Optional[int] = None,
) -> List[Dict]:
    global all_records
    unique_items: List[Dict] = []
    slots_left = None if max_new_to_append is None else max(0, int(max_new_to_append))
    batch_fps: Set[str] = set()
    batch_ids: Set[str] = set()

    if dedupe_across_scrolls and items:
        log_debug("Deduplicating before saving new records…")

    for item in items:
        if slots_left == 0:
            break
        rec = normalize_record(item)
        if not rec:
            continue
        if dedupe_across_scrolls and _record_already_saved(
            rec,
            known_fingerprints=_union_recent_dedupe_fingerprints() | batch_fps,
            known_row_ids=_union_recent_dedupe_row_ids() | batch_ids,
        ):
            continue
        fp = record_fingerprint(rec)
        rid = _record_stable_row_id(rec)
        if fp:
            batch_fps.add(fp)
        if rid:
            batch_ids.add(rid)
        unique_items.append(rec)
        all_records.append(rec)
        if slots_left is not None:
            slots_left -= 1

    return unique_items


def process_new_items_from_vlm(
    screenshot: Image.Image,
    raw_new_items: List[Dict],
    iteration_label: int,
) -> Optional[List[Dict]]:
    if not raw_new_items:
        log_debug("No new rows on this screen.")
        return []

    log_debug(f"Found {len(raw_new_items)} row(s) on screen.")
    normalized = normalize_items(raw_new_items)
    normalized = _filter_out_already_processed(normalized)
    if not normalized:
        log_debug("All visible rows were already saved.")
        return []
    log_progress("Processing new items…")
    candidates = apply_intent_prefilter(normalized)
    if candidates is None:
        return None
    if not candidates:
        log_debug("No rows matched your criteria on this screen.")
        return []
    desired = filter_desired_records_with_bbox(screenshot, candidates)
    if desired is None:
        return None
    if not desired:
        log_debug("No matching rows with valid locations on this screen.")
        return []
    log_event("SYS", f"Found {len(desired)} matching row(s) on this screen.")

    already = len(all_records)
    max_accept: Optional[int] = None
    if target_count is not None:
        max_accept = max(0, target_count - already)
        if max_accept == 0 and desired:
            log_debug(f"Already collected {target_count} records — skipping screen.")
        elif max_accept is not None and len(desired) > max_accept:
            log_debug(f"Saving up to {max_accept} more to reach limit of {target_count}.")

    unique_items = merge_items_into_records(desired, max_accept)
    if unique_items:
        move_cursor_over_records(screenshot, unique_items)
        ann = annotated_image_path(iteration_label)
        final_annotated, drawn = render_annotated_image(screenshot, unique_items)
        if drawn > 0:
            _ensure_dir_for_file(ann)
            final_annotated.save(ann)
            log_event("OUT", f"Screenshot with boxes — {format_clickable_path(ann)}")
    return unique_items


def print_unique_items(unique_items: List[Dict]) -> None:
    if not unique_items:
        log_debug("Saved 0 record(s) this step.")
        return
    log_event("OUT", f"Saved {len(unique_items)} record(s) this step:")
    for item in unique_items:
        text = (item.get("text") or "").strip()
        if text:
            log_event("OUT", f"  • {text[:160]}")


def save_session_results() -> None:
    _ensure_dir_for_file(RESULTS_PATH)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    log_event("OUT", f"This search: {len(all_records)} record(s) saved.")
    log_event("OUT", f"Results file — {format_clickable_path(RESULTS_PATH)}")
    log_event("OUT", f"Annotated images — {format_clickable_path(ANNOTATED_DIR)}")


# =============================================================================
# Pipeline — run_scroll_extraction_loop (Startup VLM → VLM 1 → 2 → LLM filter → VLM 3 → scroll)
# =============================================================================


def run_scroll_extraction_loop() -> None:
    global iteration, last_screenshot, consecutive_identical_frames, empty_document_streak
    global scroll_end_streak, target_count, all_records

    if CLIENT is None:
        raise RuntimeError("Gemini client not initialized.")

    run_startup_once()

    while True:
        current_screen = capture_screen()
        log_event("SYS", f"Scanning… (step {iteration + 1})")

        # --- First iteration: no prior frame; reuse same screenshot inside retry loops (no scroll). ---
        if last_screenshot is None:
            while True:
                log_debug("First screen — analyzing visible rows…")
                raw_new = extract_records_for_screen(current_screen)
                if raw_new is None:
                    log_debug("Row analysis failed — retrying this screen (no scroll).")
                    continue
                unique_items = process_new_items_from_vlm(current_screen, raw_new, iteration)
                if unique_items is None:
                    log_debug("BBox step failed — retrying this screen (no scroll).")
                    continue
                print_unique_items(unique_items)
                _set_last_screen_saved(unique_items)
                break

            if target_count is not None and len(all_records) >= target_count:
                log_event("OUT", f"Finished — collected {len(all_records)} limit.")
                break

            last_screenshot = current_screen
            perform_scroll_step()
            iteration += 1
            continue

        # --- Later iterations: compare last frame vs current; retry VLMs without scrolling on failure. ---
        prev_for_stop = last_screenshot
        screen_done = False
        while not screen_done:
            stop_cues = ask_scroll_stop_cues(prev_for_stop, current_screen)
            if stop_cues is None:
                log_debug("Stop-cue check failed — retrying this screen (no scroll).")
                continue

            end_action = _scroll_end_cue_action(stop_cues)
            if end_action == "stop":
                return

            empty_action = _empty_document_cue_action(
                bool(stop_cues.get("empty_sheet_or_document"))
            )
            if empty_action == "stop":
                return

            identical_action = _identical_frames_cue_action(stop_cues)
            if identical_action == "stop":
                return

            raw_new = extract_records_for_screen(current_screen, prev_for_stop)
            if raw_new is None:
                log_debug("Row analysis failed — retrying this screen (no scroll).")
                continue
            unique_items = process_new_items_from_vlm(current_screen, raw_new, iteration)
            if unique_items is None:
                log_debug("BBox step failed — retrying this screen (no scroll).")
                continue
            print_unique_items(unique_items)
            _set_last_screen_saved(unique_items)
            screen_done = True

        if target_count is not None and len(all_records) >= target_count:
            log_event("OUT", f"Finished — collected {len(all_records)} limit.")
            break

        if screen_done:
            last_screenshot = current_screen
            perform_scroll_step()
            iteration += 1


def run_one_session() -> None:
    reset_session_state()
    if dedupe_across_scrolls:
        log_debug(
            f"Dedup: skip rows saved on any of the last {DEDUPE_LAST_N_SCREENS} "
            f"screenshot steps (not whole session)."
        )
    else:
        log_event(
            "SYS",
            "Dedup off — rows saved on the last screenshot may be saved again on the next.",
        )
    log_event("SYS", "Position the window you want to scroll. Starting in 5 seconds…")
    time.sleep(5)
    run_scroll_extraction_loop()
    save_session_results()


# =============================================================================
# main() — interactive CLI (API init once; repeat searches until exit)
# =============================================================================


def main() -> None:
    global dedupe_across_scrolls, user_message

    print(
        f"\n{Fore.CYAN}{Style.BRIGHT}=== Record scroll extractor ==={Style.RESET_ALL}\n",
        file=sys.stderr,
    )
    print_script_intro()

    if not ensure_gemini_configured():
        sys.exit(1)

    while True:
        try:
            dedupe_across_scrolls = ask_skip_already_processed()
            user_message = prompt_user_query()
            if not user_message:
                log_event("SYS", "Empty input — please specify what records you want.")
                if not ask_use_again():
                    log_event("OUT", "Goodbye.")
                    break
                continue

            run_one_session()

            if not ask_use_again():
                log_event("OUT", "Goodbye.")
                break
        except KeyboardInterrupt:
            log_event("SYS", "Stopped by user (Ctrl+C).")
            if all_records:
                save_session_results()
            break
        except Exception as e:
            log_event("SYS", f"Unexpected error: {friendly_api_error(e)}")
            log_debug(str(e))
            if not ask_use_again():
                log_event("OUT", "Goodbye.")
                break


if __name__ == "__main__":
    main()