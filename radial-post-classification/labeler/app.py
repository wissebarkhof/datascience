"""FastAPI app for the Radial Post Labeler."""

import csv
import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query, Request, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from labeler import db

app = FastAPI(title="Radial Post Labeler")

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def _bsky_url(at_uri: str, handle: str) -> str:
    """Convert at://did/app.bsky.feed.post/rkey → https://bsky.app/profile/handle/post/rkey"""
    if not at_uri:
        return ""
    rkey = at_uri.rsplit("/", 1)[-1]
    return f"https://bsky.app/profile/{handle or 'unknown'}/post/{rkey}"


templates.env.globals["bsky_url"] = _bsky_url


def _filter_params(
    sort: str = "confidence_asc",
    label_filter: Optional[int] = None,
    lang: Optional[str] = None,
    reviewed: Optional[int] = None,
    unsure: Optional[int] = None,
    hard_set: Optional[int] = None,
    confidence_min: Optional[float] = None,
    confidence_max: Optional[float] = None,
    disagreement: bool = False,
    search: Optional[str] = None,
    page: int = 1,
) -> dict:
    return {
        "sort": sort,
        "label_filter": label_filter,
        "lang": lang,
        "reviewed": reviewed,
        "unsure": unsure,
        "hard_set": hard_set,
        "confidence_min": confidence_min,
        "confidence_max": confidence_max,
        "disagreement": disagreement,
        "search": search,
        "page": page,
    }


@app.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    sort: str = "confidence_asc",
    label_filter: Optional[str] = None,
    lang: Optional[str] = None,
    reviewed: Optional[str] = None,
    unsure: Optional[str] = None,
    hard_set: Optional[str] = None,
    confidence_min: Optional[str] = None,
    confidence_max: Optional[str] = None,
    disagreement: bool = False,
    search: Optional[str] = None,
    page: int = 1,
):
    # Convert empty strings to None and parse types
    label_filter_int = int(label_filter) if label_filter and label_filter.strip() else None
    reviewed_int = int(reviewed) if reviewed and reviewed.strip() else None
    unsure_int = int(unsure) if unsure and unsure.strip() else None
    hard_set_int = int(hard_set) if hard_set and hard_set.strip() else None
    confidence_min_float = float(confidence_min) if confidence_min and confidence_min.strip() else None
    confidence_max_float = float(confidence_max) if confidence_max and confidence_max.strip() else None
    lang_str = lang if lang and lang.strip() else None
    search_str = search if search and search.strip() else None

    params = _filter_params(
        sort, label_filter_int, lang_str, reviewed_int, unsure_int, hard_set_int,
        confidence_min_float, confidence_max_float, disagreement, search_str, page,
    )
    result = db.get_posts(**params)
    stats = db.get_stats()
    languages = db.get_languages()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            **result,
            "stats": stats,
            "languages": languages,
            "filters": params,
        },
    )


@app.get("/posts", response_class=HTMLResponse)
async def posts_partial(
    request: Request,
    sort: str = "confidence_asc",
    label_filter: Optional[str] = None,
    lang: Optional[str] = None,
    reviewed: Optional[str] = None,
    unsure: Optional[str] = None,
    hard_set: Optional[str] = None,
    confidence_min: Optional[str] = None,
    confidence_max: Optional[str] = None,
    disagreement: bool = False,
    search: Optional[str] = None,
    page: int = 1,
):
    # Convert empty strings to None and parse types
    label_filter_int = int(label_filter) if label_filter and label_filter.strip() else None
    reviewed_int = int(reviewed) if reviewed and reviewed.strip() else None
    unsure_int = int(unsure) if unsure and unsure.strip() else None
    hard_set_int = int(hard_set) if hard_set and hard_set.strip() else None
    confidence_min_float = float(confidence_min) if confidence_min and confidence_min.strip() else None
    confidence_max_float = float(confidence_max) if confidence_max.strip() else None
    lang_str = lang if lang and lang.strip() else None
    search_str = search if search and search.strip() else None

    params = _filter_params(
        sort, label_filter_int, lang_str, reviewed_int, unsure_int, hard_set_int,
        confidence_min_float, confidence_max_float, disagreement, search_str, page,
    )
    result = db.get_posts(**params)

    # Direct browser request (refresh) → return full page; HTMX request → return partial
    if "HX-Request" not in request.headers:
        stats = db.get_stats()
        languages = db.get_languages()
        return templates.TemplateResponse(
            "index.html",
            {"request": request, **result, "stats": stats, "languages": languages, "filters": params},
        )

    return templates.TemplateResponse(
        "partials/post_table.html",
        {"request": request, **result, "filters": params},
    )


@app.post("/posts/{post_id}/label", response_class=HTMLResponse)
async def label_post(
    request: Request,
    post_id: int,
    label: int = Form(...),
    note: str = Form(""),
):
    post = db.set_label(post_id, label, note)
    stats = db.get_stats()
    return templates.TemplateResponse(
        "partials/post_row.html",
        {"request": request, "post": post, "stats": stats},
        headers={"HX-Trigger": "statsUpdated"},
    )


@app.post("/posts/{post_id}/unsure", response_class=HTMLResponse)
async def toggle_unsure(request: Request, post_id: int):
    post = db.toggle_unsure(post_id)
    stats = db.get_stats()
    return templates.TemplateResponse(
        "partials/post_row.html",
        {"request": request, "post": post, "stats": stats},
        headers={"HX-Trigger": "statsUpdated"},
    )


@app.post("/posts/{post_id}/hard-set", response_class=HTMLResponse)
async def toggle_hard_set(request: Request, post_id: int):
    post = db.toggle_hard_set(post_id)
    stats = db.get_stats()
    return templates.TemplateResponse(
        "partials/post_row.html",
        {"request": request, "post": post, "stats": stats},
        headers={"HX-Trigger": "statsUpdated"},
    )


@app.get("/posts/{post_id}/embed-page", response_class=HTMLResponse)
async def embed_page(request: Request, post_id: int):
    post = db.get_post(post_id)
    if not post:
        return HTMLResponse("<p>Post not found</p>", status_code=404)
    bsky_url = _bsky_url(post["at_uri"], post["author_handle"])
    return templates.TemplateResponse(
        "embed_page.html",
        {
            "request": request,
            "post": post,
            "bsky_url": bsky_url,
        },
    )


@app.get("/stats", response_class=HTMLResponse)
async def stats_partial(request: Request):
    stats = db.get_stats()
    return templates.TemplateResponse(
        "partials/stats.html",
        {"request": request, "stats": stats},
    )


def _rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


@app.get("/export/hard-test-set")
async def export_hard_test_set():
    rows = db.export_hard_test_set()
    content = _rows_to_csv(rows)
    return StreamingResponse(
        iter([content]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=hard-test-set.csv"},
    )


@app.get("/export/corrections")
async def export_corrections():
    rows = db.export_corrections()
    content = _rows_to_csv(rows)
    return StreamingResponse(
        iter([content]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=corrections.csv"},
    )
