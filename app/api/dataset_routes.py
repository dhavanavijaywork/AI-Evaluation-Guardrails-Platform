"""Dataset upload, validation, CRUD, and export endpoints."""

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.database import get_db
from app.database.repository import (
    add_or_update_test_case,
    create_or_update_dataset,
    delete_dataset,
    delete_test_case,
    get_dataset_by_name_or_id,
    get_dataset_test_cases,
    list_datasets,
)
from app.schemas.evaluation import TestCaseSchema
from app.utils.helpers import safe_filename

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


def validate_dataset_payload(raw_data: Any, max_items: int = 500) -> list[dict[str, Any]]:
    """Validate uploaded JSON dataset structure and return normalized test cases."""
    if isinstance(raw_data, dict):
        items_raw = raw_data.get("test_cases") or raw_data.get("items") or raw_data.get("data")
        if items_raw is None:
            raise ValueError(
                "JSON object must contain a 'test_cases', 'items', or 'data' array."
            )
    elif isinstance(raw_data, list):
        items_raw = raw_data
    else:
        raise ValueError("Uploaded dataset JSON must be an array of test cases or an object containing 'test_cases'.")

    if not isinstance(items_raw, list) or len(items_raw) == 0:
        raise ValueError("Dataset must contain at least one test case.")

    if len(items_raw) > max_items:
        raise ValueError(f"Dataset exceeds maximum allowed item count ({max_items}).")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    for idx, entry in enumerate(items_raw):
        if not isinstance(entry, dict):
            errors.append(f"Item #{idx + 1}: must be a JSON object.")
            continue
        try:
            tc = TestCaseSchema.model_validate(entry)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(x) for x in first_err.get("loc", []))
            errors.append(f"Item #{idx + 1} ({loc}): {first_err.get('msg')}")
            continue
        if tc.test_id in seen_ids:
            errors.append(f"Item #{idx + 1}: duplicate test_id '{tc.test_id}'.")
            continue
        seen_ids.add(tc.test_id)
        dumped = tc.model_dump()
        dumped["retrieved_context"] = [
            d if isinstance(d, dict) else d for d in dumped["retrieved_context"]
        ]
        validated.append(dumped)

    if errors:
        preview = "; ".join(errors[:5])
        suffix = f" (+{len(errors) - 5} more errors)" if len(errors) > 5 else ""
        raise ValueError(f"Dataset validation failed: {preview}{suffix}")

    return validated


@router.get("")
def get_datasets(db: Session = Depends(get_db)) -> dict[str, Any]:
    """List all registered evaluation datasets."""
    datasets = list_datasets(db)
    return {
        "count": len(datasets),
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "description": d.description,
                "filename": d.filename,
                "dataset_type": d.dataset_type,
                "item_count": d.item_count,
                "created_at": d.created_at.isoformat() if d.created_at else None,
                "updated_at": d.updated_at.isoformat() if d.updated_at else None,
            }
            for d in datasets
        ],
    }


@router.get("/{dataset_identifier}")
def get_dataset_detail(dataset_identifier: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Retrieve dataset metadata and all test cases."""
    ds = get_dataset_by_name_or_id(db, dataset_identifier)
    if ds is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset '{dataset_identifier}' not found.",
        )
    cases = get_dataset_test_cases(db, ds.id)
    return {
        "id": ds.id,
        "name": ds.name,
        "description": ds.description,
        "filename": ds.filename,
        "dataset_type": ds.dataset_type,
        "item_count": ds.item_count,
        "test_cases": [
            {
                "test_id": c.test_id,
                "question": c.question,
                "expected_answer": c.expected_answer,
                "generated_answer": c.generated_answer,
                "retrieved_context": c.retrieved_context,
                "source_citations": c.source_citations,
                "expected_outcome": c.expected_outcome,
                "category": c.category,
                "metadata": c.metadata_json,
            }
            for c in cases
        ],
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    description: str = Form(default=""),
    dataset_type: str = Form(default="custom"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Upload and validate a JSON evaluation dataset (enforcing size & schema checks)."""
    settings = get_settings()

    try:
        clean_name = safe_filename(file.filename or "dataset.json", allowed_extensions=(".json",))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    content = await file.read(settings.max_upload_size_bytes + 1)
    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds the {settings.max_upload_size_mb} MB limit.",
        )
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        raw_data = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid UTF-8 JSON file: {exc}",
        ) from exc

    try:
        validated_items = validate_dataset_payload(raw_data, max_items=settings.max_dataset_items)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    dataset_name = (name or "").strip() or (
        raw_data.get("name") if isinstance(raw_data, dict) else None
    ) or clean_name.rsplit(".", 1)[0]

    ds = create_or_update_dataset(
        db=db,
        name=str(dataset_name)[:150],
        description=description or (raw_data.get("description", "") if isinstance(raw_data, dict) else ""),
        filename=clean_name,
        dataset_type=dataset_type,
        items=validated_items,
        replace_items=True,
    )
    return {
        "message": f"Dataset '{ds.name}' uploaded and validated successfully.",
        "id": ds.id,
        "name": ds.name,
        "item_count": ds.item_count,
    }


@router.post("/{dataset_identifier}/cases", status_code=status.HTTP_200_OK)
def upsert_test_case_endpoint(
    dataset_identifier: str,
    payload: TestCaseSchema,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Add or update a single test case within an existing dataset."""
    ds = get_dataset_by_name_or_id(db, dataset_identifier)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_identifier}' not found.")
    tc = add_or_update_test_case(db, ds.id, payload.model_dump())
    return {"message": f"Test case '{tc.test_id}' saved.", "test_id": tc.test_id, "dataset": ds.name}


@router.delete("/{dataset_identifier}/cases/{test_id}")
def delete_test_case_endpoint(
    dataset_identifier: str,
    test_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Delete a test case from a dataset."""
    ds = get_dataset_by_name_or_id(db, dataset_identifier)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_identifier}' not found.")
    deleted = delete_test_case(db, ds.id, test_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Test case '{test_id}' not found.")
    return {"message": f"Test case '{test_id}' deleted.", "dataset": ds.name}


@router.delete("/{dataset_identifier}")
def delete_dataset_endpoint(dataset_identifier: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Delete a dataset and its test cases."""
    ds = get_dataset_by_name_or_id(db, dataset_identifier)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_identifier}' not found.")
    delete_dataset(db, ds.id)
    return {"message": f"Dataset '{ds.name}' deleted."}
