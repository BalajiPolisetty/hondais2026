import numpy as np
import pandas as pd
from dash import dcc, html
import dash_bootstrap_components as dbc


SPECIALTIES_TABLE = "healthcare.virtue_foundation_dataset.unique_specialties"

TIER_CONFIG = [
    ("tab-tier1", "tier1", "Tier 1", "Critical Medical Matching", "#C41E3A"),
    ("tab-tier2", "tier2", "Tier 2", "Facility Classification & Capacity", "#F79009"),
    ("tab-tier3", "tier3", "Tier 3", "Accessibility & Logistics", "#FDB022"),
    ("tab-tier4", "tier4", "Tier 4", "Operational Information", "#0875E1"),
    ("tab-tier5", "tier5", "Tier 5", "Web & Contact", "#667085"),
]

MODAL_TAB_FIELDS = {
    "tab-tier1": [
        ("Specialties", "specialties"),
        ("Procedures", "procedure"),
        ("Equipment", "equipment"),
        ("Capabilities", "capability"),
    ],
    "tab-tier2": [
        ("Facility Type", "facilityTypeId"),
        ("Capacity", "capacity"),
        ("Number of Doctors", "numberDoctors"),
    ],
    "tab-tier3": [
        ("Latitude", "latitude"),
        ("Longitude", "longitude"),
        ("City", "address_city"),
        ("State / Region", "address_stateOrRegion"),
        ("Phone Number", "phone_numbers"),
    ],
    "tab-tier4": [
        ("Description", "description"),
    ],
    "tab-tier5": [
        ("Websites", "websites"),
        ("Email", "email"),
    ],
}

DEFAULT_SPECIALTY_OPTIONS = [
    {"label": "Internal Medicine", "value": "Internal Medicine"},
    {"label": "ER", "value": "ER"},
]


def format_facility_value(value) -> str:
    if pd.isna(value):
        return "Not provided"
    text = str(value).strip()
    if text in {"", "null", "None", "[]"}:
        return "Not provided"
    return text


def build_score_breakdown(record: dict) -> list:
    score_fields = [
        ("Specialties", "specialties_score"),
        ("Procedures", "procedure_score"),
        ("Equipment", "equipment_score"),
        ("Capability", "capability_score"),
        ("Facility Type", "facility_type_score"),
        ("Capacity", "capacity_score"),
        ("Doctors", "doctors_score"),
        ("Coordinates", "coordinates_score"),
        ("Address", "address_score"),
        ("Phone", "phone_score"),
    ]
    return [
        html.Div([
            html.Span(label, className="fw-semibold"),
            html.Span(f"{float(record.get(field, 0.0)):.1f}", className="float-end text-muted"),
        ], className="mb-2")
        for label, field in score_fields
    ]


def _extract_specialty_values(raw_value) -> list[str]:
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return []

    text = str(raw_value).strip()
    if text in {"", "[]", "null", "None"}:
        return []

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
        return [
            part.strip().strip("\"'")
            for part in text.split(",")
            if part.strip().strip("\"'")
        ]

    return [text]


def load_specialty_options(facilities: pd.DataFrame, should_use_databricks: bool, run_query) -> list[dict]:
    specialty_values: set[str] = set()

    if should_use_databricks:
        try:
            specialty_df = run_query(f"SELECT * FROM {SPECIALTIES_TABLE} LIMIT 10000")
            if not specialty_df.empty:
                first_col = specialty_df.columns[0]
                for raw_value in specialty_df[first_col].tolist():
                    specialty_values.update(_extract_specialty_values(raw_value))
        except Exception as exc:
            print(f"Specialties table unavailable ({exc}). Falling back to facility data.")

    if not specialty_values and facilities is not None and "specialties" in facilities.columns:
        for raw_value in facilities["specialties"].tolist():
            specialty_values.update(_extract_specialty_values(raw_value))

    if not specialty_values:
        return DEFAULT_SPECIALTY_OPTIONS

    return [
        {"label": specialty, "value": specialty}
        for specialty in sorted(specialty_values, key=str.lower)
    ]


def normalize_field_input(field_name: str, value, specialty_options: list[dict]):
    if field_name == "specialties":
        if value is None:
            return None
        allowed_values = {option["value"] for option in specialty_options}
        if isinstance(value, (list, tuple)):
            selections = [str(item).strip() for item in value if str(item).strip() in allowed_values]
        else:
            text_value = str(value).strip()
            selections = [text_value] if text_value in allowed_values else []

        return f"[{','.join(selections)}]" if selections else None

    text_value = "" if value is None else str(value).strip()
    return None if text_value == "" else text_value


def _field_widget(record: dict, label: str, field: str, specialty_options: list[dict]):
    if field == "specialties":
        allowed_values = {option["value"] for option in specialty_options}
        selected_values = [
            specialty
            for specialty in _extract_specialty_values(record.get(field))
            if specialty in allowed_values
        ]

        return dbc.Col([
            html.Div(label, className="text-muted small text-uppercase mb-1"),
            dcc.Dropdown(
                id={"type": "field-input", "field": field},
                options=specialty_options,
                value=selected_values,
                placeholder="Select specialties...",
                multi=True,
                clearable=True,
                className="mb-3",
                style={"borderColor": "#F79009", "background": "#FFFBF5"} if not selected_values else {},
            ),
        ], md=6)

    value = format_facility_value(record.get(field))
    is_missing = value == "Not provided"
    return dbc.Col([
        html.Div(label, className="text-muted small text-uppercase mb-1"),
        dbc.Input(
            id={"type": "field-input", "field": field},
            value="" if is_missing else value,
            placeholder=f"Enter {label.lower()}...",
            type="text",
            debounce=True,
            className="mb-3",
            style={"borderColor": "#F79009", "background": "#FFFBF5"} if is_missing else {},
        ),
    ], md=6)


def build_editor_content(record: dict, specialty_options: list[dict], active_item: str = "tier1"):
    items = []
    for tab_id, item_id, tier_num, tier_name, color in TIER_CONFIG:
        fields = MODAL_TAB_FIELDS.get(tab_id, [])
        filled = sum(
            1 for _, field_name in fields
            if format_facility_value(record.get(field_name)) != "Not provided"
        )
        total = len(fields)
        badge_color = "success" if filled == total else ("warning" if filled > 0 else "danger")

        title = html.Div([
            html.Span("●", style={"color": color, "fontSize": "1.1rem", "marginRight": "8px"}),
            html.Span(tier_num, style={"fontWeight": "700", "color": color, "marginRight": "6px"}),
            html.Span("—", style={"color": "#98A2B3", "margin": "0 6px"}),
            html.Span(tier_name, style={"fontWeight": "600", "color": "#101828", "flex": "1"}),
            dbc.Badge(
                f"{filled}/{total} fields filled",
                color=badge_color,
                className="ms-3",
                style={"fontSize": "0.72rem", "fontWeight": "600"},
            ),
        ], style={"display": "flex", "alignItems": "center", "width": "100%"})

        body = dbc.Row(
            [_field_widget(record, label, field_name, specialty_options) for label, field_name in fields],
            className="pt-2",
        )
        items.append(dbc.AccordionItem(body, title=title, item_id=item_id))

    return dbc.Accordion(items, id="editor-accordion", active_item=active_item, always_open=False, flush=True)


def build_editor_modal():
    return dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle(id="modal-title")),
        dbc.ModalBody([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Quality Score"),
                        dbc.CardBody([
                            html.H2(id="current-score", className="text-center"),
                            html.H4(id="current-grade", className="text-center text-muted"),
                            dbc.Progress(id="score-progress", className="mb-3"),
                            html.Hr(),
                            html.H5("Score Breakdown:"),
                            html.Div(id="score-breakdown"),
                        ]),
                    ], className="modal-panel border-0")
                ], width=4),
                dbc.Col([
                    html.Div(id="editor-content")
                ], width=8),
            ]),
            dbc.Row([
                dbc.Col([
                    dcc.Loading(
                        id="recommendation-loading",
                        type="default",
                        children=html.Div(id="ai-recommendation-content")
                    )
                ], width=12)
            ], className="mt-3")
        ]),
        dbc.ModalFooter([
            dbc.Button("Cancel", id="cancel-edit", color="secondary"),
            dbc.Button(
                [html.I(className="me-2"), "Get AI Insights"],
                id="get-insights-btn",
                color="info",
                className="ms-auto me-2",
            ),
            dbc.Button("Save Changes", id="save-edit", color="primary", className="btn-databricks"),
        ]),
    ], id="editor-modal", size="xl", is_open=False, scrollable=True)