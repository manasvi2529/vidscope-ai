"""VIDSCOPE AI SaaS visual identity, CSS design tokens, and Evidence Network SVGs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REPORTS_DIR = _REPO_ROOT / "eval" / "reports"
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"

GITHUB_REPO_URL = "https://github.com/manasvi2529/vidscope-ai"
GITHUB_README_URL = "https://github.com/manasvi2529/vidscope-ai#readme"
GITHUB_ARCH_URL = "https://github.com/manasvi2529/vidscope-ai/blob/master/docs/ARCHITECTURE.md"

_DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --vs-bg: #060a14;
    --vs-surface: #0d1424;
    --vs-surface-elevated: #121c32;
    --vs-surface-muted: #16223b;
    --vs-border: rgba(148, 163, 184, 0.17);
    --vs-border-strong: rgba(59, 130, 246, 0.42);
    --vs-text: #f8fafc;
    --vs-text-muted: #cbd5e1;
    --vs-text-dim: #94a3b8;
    --vs-blue: #3b82f6;
    --vs-blue-bright: #38bdf8;
    --vs-violet: #8b5cf6;
    --vs-emerald: #10b981;
    --vs-amber: #f59e0b;
    --vs-rose: #f43f5e;
    --vs-radius-sm: 8px;
    --vs-radius-md: 12px;
    --vs-radius-lg: 16px;
    --vs-font-display: 'Space Grotesk', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --vs-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --vs-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, [class*="stApp"], [data-testid="stAppViewContainer"] {
    background-color: var(--vs-bg) !important;
    color: var(--vs-text) !important;
    font-family: var(--vs-font-sans) !important;
    overflow-x: hidden !important;
    max-width: 100% !important;
}

.stApp {
    background-image:
        radial-gradient(ellipse 80% 50% at 15% -10%, rgba(59, 130, 246, 0.14), transparent 60%),
        radial-gradient(ellipse 65% 45% at 88% 8%, rgba(139, 92, 246, 0.10), transparent 60%),
        linear-gradient(rgba(148, 163, 184, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.03) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 44px 44px, 44px 44px !important;
    background-attachment: fixed !important;
}

/* Hide default Streamlit chrome while keeping mobile sidebar toggle accessible */
#MainMenu, footer, [data-testid="stDeployButton"] {
    visibility: hidden !important;
    height: 0 !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1260px !important;
    padding-top: 1.35rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

h1, h2, h3, h4, .vs-display {
    font-family: var(--vs-font-display) !important;
    letter-spacing: -0.02em;
    color: var(--vs-text) !important;
}

p, li, label, .stMarkdown {
    color: var(--vs-text-muted);
    line-height: 1.6;
}

code, pre, .vs-mono {
    font-family: var(--vs-font-mono) !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090f1d 0%, #070b15 100%) !important;
    border-right: 1px solid var(--vs-border) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: var(--vs-radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: -0.01em;
    transition: transform 140ms ease, border-color 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
    border: 1px solid var(--vs-border) !important;
    background-color: var(--vs-surface-elevated) !important;
    color: var(--vs-text) !important;
    min-height: 2.5rem;
}

.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    border-color: var(--vs-border-strong) !important;
    background-color: var(--vs-surface-muted) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb 0%, #3b82f6 55%, #4f46e5 100%) !important;
    border: 1px solid rgba(147, 197, 253, 0.35) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 24px -8px rgba(37, 99, 235, 0.65);
}

.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
    box-shadow: 0 10px 28px -6px rgba(59, 130, 246, 0.78);
    border-color: rgba(191, 219, 254, 0.65) !important;
}

/* Form controls */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
    background-color: var(--vs-surface) !important;
    border: 1px solid var(--vs-border) !important;
    border-radius: var(--vs-radius-sm) !important;
    color: var(--vs-text) !important;
}

[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
    border-color: var(--vs-blue) !important;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.18) !important;
}

/* Metrics & Expanders */
[data-testid="stMetric"] {
    background: var(--vs-surface);
    border: 1px solid var(--vs-border);
    border-radius: var(--vs-radius-md);
    padding: 0.85rem 0.95rem !important;
}

[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {
    color: var(--vs-text-dim) !important;
    font-size: 0.74rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.25 !important;
}

[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color: var(--vs-text) !important;
    font-family: var(--vs-font-display) !important;
    font-size: clamp(1.08rem, 1.65vw, 1.32rem) !important;
    white-space: nowrap !important;
}

[data-testid="stExpander"] {
    background-color: var(--vs-surface) !important;
    border: 1px solid var(--vs-border) !important;
    border-radius: var(--vs-radius-md) !important;
}

/* Custom SaaS layout primitives */
.vs-topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    padding: 0.75rem 1.25rem;
    background: rgba(13, 20, 36, 0.86);
    border: 1px solid var(--vs-border);
    border-radius: var(--vs-radius-lg);
    backdrop-filter: blur(10px);
    margin-bottom: 1.5rem;
}

.vs-nav-links {
    display: flex;
    align-items: center;
    gap: 1.4rem;
    flex-wrap: wrap;
}

.vs-nav-links a {
    color: var(--vs-text-muted);
    text-decoration: none;
    font-size: 0.88rem;
    font-weight: 500;
    transition: color 120ms ease;
}

.vs-nav-links a:hover {
    color: var(--vs-blue-bright);
}

.vs-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.28);
    background: rgba(37, 99, 235, 0.12);
    color: #93c5fd;
    font-family: var(--vs-font-mono);
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.03em;
    margin-bottom: 1rem;
}

.vs-hero-title {
    font-family: var(--vs-font-display);
    font-size: clamp(2.15rem, 4.2vw, 3.35rem);
    font-weight: 700;
    line-height: 1.09;
    letter-spacing: -0.03em;
    color: #f8fafc;
    margin: 0 0 1.05rem 0;
}

.vs-hero-title span.vs-accent {
    background: linear-gradient(120deg, #60a5fa 0%, #38bdf8 48%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.vs-hero-sub {
    font-size: 1.08rem;
    line-height: 1.65;
    color: #cbd5e1;
    max-width: 56ch;
    margin-bottom: 1.5rem;
}

.vs-card {
    background: var(--vs-surface);
    border: 1px solid var(--vs-border);
    border-radius: var(--vs-radius-lg);
    padding: 1.25rem 1.35rem;
    box-shadow: 0 16px 36px -24px rgba(0, 0, 0, 0.85);
}

.vs-card-elevated {
    background: linear-gradient(180deg, rgba(18, 28, 50, 0.96) 0%, rgba(13, 20, 36, 0.96) 100%);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-radius: var(--vs-radius-lg);
    padding: 1.35rem 1.45rem;
    box-shadow: 0 20px 44px -26px rgba(37, 99, 235, 0.32);
}

.vs-card-violet {
    background: linear-gradient(180deg, rgba(22, 24, 48, 0.95) 0%, rgba(13, 20, 36, 0.96) 100%);
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: var(--vs-radius-lg);
    padding: 1.35rem 1.45rem;
}

.vs-section-head {
    margin: 2.2rem 0 1.15rem 0;
}

.vs-section-kicker {
    font-family: var(--vs-font-mono);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #60a5fa;
    margin-bottom: 0.35rem;
}

.vs-section-title {
    font-family: var(--vs-font-display);
    font-size: clamp(1.45rem, 2.5vw, 2.05rem);
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.45rem 0;
}

.vs-section-desc {
    color: #94a3b8;
    font-size: 0.96rem;
    max-width: 68ch;
}

.vs-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    font-family: var(--vs-font-mono);
    letter-spacing: 0.02em;
    border: 1px solid transparent;
}

.vs-pill-blue {
    background: rgba(59, 130, 246, 0.14);
    border-color: rgba(59, 130, 246, 0.35);
    color: #93c5fd;
}

.vs-pill-violet {
    background: rgba(139, 92, 246, 0.14);
    border-color: rgba(139, 92, 246, 0.36);
    color: #c4b5fd;
}

.vs-pill-green {
    background: rgba(16, 185, 129, 0.13);
    border-color: rgba(16, 185, 129, 0.34);
    color: #6ee7b7;
}

.vs-pill-amber {
    background: rgba(245, 158, 11, 0.13);
    border-color: rgba(245, 158, 11, 0.34);
    color: #fcd34d;
}

.vs-pill-rose {
    background: rgba(244, 63, 94, 0.14);
    border-color: rgba(244, 63, 94, 0.35);
    color: #fda4af;
}

.vs-pill-slate {
    background: rgba(148, 163, 184, 0.12);
    border-color: rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

.vs-trail-node {
    background: var(--vs-surface);
    border: 1px solid var(--vs-border);
    border-left: 3px solid var(--vs-blue);
    border-radius: var(--vs-radius-md);
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.7rem;
}

.vs-trail-node.is-violet {
    border-left-color: var(--vs-violet);
}

.vs-trail-node.is-emerald {
    border-left-color: var(--vs-emerald);
}

.vs-trail-node.is-amber {
    border-left-color: var(--vs-amber);
}

.vs-workspace-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.85rem;
    padding: 0.9rem 1.2rem;
    background: var(--vs-surface);
    border: 1px solid var(--vs-border);
    border-radius: var(--vs-radius-md);
    margin-bottom: 1.2rem;
}

.vs-step-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 0.55rem;
    margin: 0.65rem 0 1.2rem 0;
}

.vs-step-chip {
    background: var(--vs-surface);
    border: 1px solid var(--vs-border);
    border-radius: var(--vs-radius-sm);
    padding: 0.55rem 0.7rem;
    font-size: 0.77rem;
    color: var(--vs-text-dim);
    word-break: normal;
    overflow-wrap: break-word;
}

.vs-step-chip strong {
    display: block;
    color: var(--vs-text);
    font-size: 0.8rem;
    margin-top: 0.12rem;
}

.vs-step-chip.is-done {
    border-color: rgba(16, 185, 129, 0.40);
    background: rgba(16, 185, 129, 0.08);
}

.vs-step-chip.is-active {
    border-color: rgba(59, 130, 246, 0.55);
    background: rgba(59, 130, 246, 0.12);
}

.vs-footer {
    margin-top: 3rem;
    padding: 1.6rem 0 0.75rem 0;
    border-top: 1px solid var(--vs-border);
    color: var(--vs-text-dim);
    font-size: 0.86rem;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-top: 0.85rem !important;
    }
    .vs-topnav {
        flex-direction: column;
        align-items: flex-start;
        padding: 0.85rem 1rem;
    }
    .vs-nav-links {
        gap: 0.85rem;
    }
    .vs-step-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
"""


def inject_design_system() -> None:
    """Inject the VIDSCOPE AI CSS tokens, typography, accessibility, and responsive rules."""
    st.markdown(_DESIGN_CSS, unsafe_allow_html=True)


def esc(value: Any) -> str:
    """Safely HTML-escape arbitrary user/database strings before rendering HTML cards."""
    return html.escape("" if value is None else str(value), quote=True)


def status_pill_html(label: str, tone: str = "blue") -> str:
    """Render a compact status/provenance pill badge."""
    allowed = {"blue", "violet", "green", "amber", "rose", "slate"}
    resolved = tone if tone in allowed else "blue"
    return f'<span class="vs-pill vs-pill-{resolved}">{esc(label)}</span>'


def brand_logo_svg(*, compact: bool = False) -> str:
    """Return the original VIDSCOPE AI evidence-network SVG wordmark."""
    subtitle = "" if compact else '<text x="44" y="33" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace" letter-spacing="1.4">EVIDENCE INTELLIGENCE</text>'
    height = 34 if compact else 40
    title_y = 21 if compact else 19
    return (
        f'<svg width="218" height="{height}" viewBox="0 0 218 {height}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="VIDSCOPE AI">'
        '<rect x="2" y="4" width="28" height="28" rx="8" fill="#0d1424" stroke="#3b82f6" stroke-width="1.5"/>'
        '<circle cx="10.5" cy="12.5" r="2.3" fill="#38bdf8"/>'
        '<circle cx="10.5" cy="23.5" r="2.3" fill="#8b5cf6"/>'
        '<circle cx="21.5" cy="18" r="2.7" fill="#f8fafc" stroke="#3b82f6" stroke-width="1.3"/>'
        '<line x1="12.5" y1="13.6" x2="19.1" y2="16.9" stroke="#38bdf8" stroke-width="1.35"/>'
        '<line x1="12.5" y1="22.4" x2="19.1" y2="19.1" stroke="#8b5cf6" stroke-width="1.35"/>'
        f'<text x="44" y="{title_y}" fill="#f8fafc" font-size="16" font-weight="700" font-family="Space Grotesk, sans-serif" letter-spacing="-0.02em">VIDSCOPE <tspan fill="#38bdf8">AI</tspan></text>'
        f"{subtitle}"
        "</svg>"
    )


def evidence_network_hero_svg() -> str:
    """Original visual centerpiece illustrating Videos -> Segments -> Claims -> Evidence -> Findings."""
    lines = [
        '<svg viewBox="0 0 560 400" width="100%" style="display:block;width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Evidence Network Architecture">',
        '<defs>',
        '<linearGradient id="vsCardGrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#121c32"/><stop offset="100%" stop-color="#0b1120"/></linearGradient>',
        '<linearGradient id="vsLineBlue" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#3b82f6"/></linearGradient>',
        '<linearGradient id="vsLineViolet" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#a78bfa"/><stop offset="100%" stop-color="#3b82f6"/></linearGradient>',
        '</defs>',
        '<rect x="4" y="4" width="552" height="392" rx="16" fill="url(#vsCardGrad)" stroke="rgba(148,163,184,0.22)" stroke-width="1.2"/>',
        '<text x="24" y="32" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace" letter-spacing="1.2">VIDSCOPE TRACEABILITY GRAPH // MULTI-VIDEO PIPELINE</text>',
        '<path d="M 164 95 C 205 95, 200 140, 236 140" stroke="url(#vsLineBlue)" stroke-width="2" fill="none" opacity="0.88"/>',
        '<path d="M 164 195 C 205 195, 200 154, 236 154" stroke="url(#vsLineBlue)" stroke-width="2" fill="none" opacity="0.88"/>',
        '<path d="M 164 295 C 205 295, 200 265, 236 265" stroke="url(#vsLineViolet)" stroke-width="2" stroke-dasharray="5 4" fill="none" opacity="0.88"/>',
        '<path d="M 378 147 C 405 147, 405 200, 424 200" stroke="#10b981" stroke-width="2" fill="none" opacity="0.9"/>',
        '<path d="M 378 265 C 405 265, 405 215, 424 215" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4 4" fill="none" opacity="0.9"/>',
        '<rect x="24" y="64" width="140" height="62" rx="10" fill="#0d1424" stroke="#3b82f6" stroke-opacity="0.55"/>',
        '<text x="36" y="84" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace">SOURCE VIDEO 01</text>',
        '<text x="36" y="101" fill="#f8fafc" font-size="11.5" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">Neural Nets Ch. 1</text>',
        '<text x="36" y="117" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace">[05:42] · seg #148</text>',
        '<rect x="24" y="164" width="140" height="62" rx="10" fill="#0d1424" stroke="#3b82f6" stroke-opacity="0.55"/>',
        '<text x="36" y="184" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace">SOURCE VIDEO 02</text>',
        '<text x="36" y="201" fill="#f8fafc" font-size="11.5" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">Gradient Descent</text>',
        '<text x="36" y="217" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace">[08:17] · seg #412</text>',
        '<rect x="24" y="264" width="140" height="62" rx="10" fill="#0d1424" stroke="#8b5cf6" stroke-opacity="0.55"/>',
        '<text x="36" y="284" fill="#c4b5fd" font-size="9.5" font-family="JetBrains Mono, monospace">SOURCE VIDEO 03</text>',
        '<text x="36" y="301" fill="#f8fafc" font-size="11.5" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">StatQuest Backprop</text>',
        '<text x="36" y="317" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace">[04:19] · seg #987</text>',
        '<rect x="236" y="106" width="142" height="82" rx="10" fill="#131f38" stroke="#38bdf8" stroke-opacity="0.6"/>',
        '<text x="248" y="126" fill="#6ee7b7" font-size="9.5" font-family="JetBrains Mono, monospace">SUPPORTING EVIDENCE</text>',
        '<text x="248" y="144" fill="#f8fafc" font-size="11" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">Weights + negative</text>',
        '<text x="248" y="159" fill="#f8fafc" font-size="11" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">gradient step alignment</text>',
        '<text x="248" y="177" fill="#93c5fd" font-size="9.5" font-family="JetBrains Mono, monospace">Hybrid RRF · E1, E2</text>',
        '<rect x="236" y="224" width="142" height="82" rx="10" fill="#171934" stroke="#a78bfa" stroke-opacity="0.6"/>',
        '<text x="248" y="244" fill="#fcd34d" font-size="9.5" font-family="JetBrains Mono, monospace">CONFLICT / PERSPECTIVE</text>',
        '<text x="248" y="262" fill="#f8fafc" font-size="11" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">Notation &amp; intuition</text>',
        '<text x="248" y="277" fill="#f8fafc" font-size="11" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">scope check (Human QA)</text>',
        '<text x="248" y="295" fill="#c4b5fd" font-size="9.5" font-family="JetBrains Mono, monospace">Diff Context · E3</text>',
        '<rect x="424" y="138" width="114" height="134" rx="12" fill="#0d1b2e" stroke="#10b981" stroke-opacity="0.68" stroke-width="1.4"/>',
        '<text x="435" y="160" fill="#6ee7b7" font-size="9.5" font-family="JetBrains Mono, monospace">FINDING</text>',
        '<text x="435" y="180" fill="#f8fafc" font-size="11.5" font-weight="700" font-family="Space Grotesk, sans-serif">Cited Claim</text>',
        '<text x="435" y="198" fill="#cbd5e1" font-size="10" font-family="Plus Jakarta Sans, sans-serif">Sufficiency:</text>',
        '<text x="435" y="213" fill="#6ee7b7" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">SUFFICIENT</text>',
        '<text x="435" y="236" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace">3 sources checked</text>',
        '<text x="435" y="253" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace">0 unverified IDs</text>',
        '<text x="24" y="370" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">Videos  &#8594;  Segments  &#8594;  Claims  &#8594;  Evidence  &#8594;  Cited Findings</text>',
        '</svg>',
    ]
    return "".join(lines)


def evidence_flow_strip_svg() -> str:
    """Compact horizontal Evidence Network strip reused across Workspace and Empty States."""
    parts = [
        '<svg viewBox="0 0 760 66" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Videos to Findings Lineage">',
        '<rect x="2" y="8" width="128" height="48" rx="9" fill="#0d1424" stroke="#3b82f6" stroke-opacity="0.5"/>',
        '<text x="66" y="30" fill="#f8fafc" font-size="11.5" font-weight="600" text-anchor="middle" font-family="Space Grotesk, sans-serif">Multiple Videos</text>',
        '<text x="66" y="45" fill="#94a3b8" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">URLs &amp; Uploads</text>',
        '<path d="M 134 32 L 154 32" stroke="#38bdf8" stroke-width="1.8"/>',
        '<rect x="158" y="8" width="128" height="48" rx="9" fill="#0d1424" stroke="#3b82f6" stroke-opacity="0.5"/>',
        '<text x="222" y="30" fill="#f8fafc" font-size="11.5" font-weight="600" text-anchor="middle" font-family="Space Grotesk, sans-serif">Transcript Segs</text>',
        '<text x="222" y="45" fill="#94a3b8" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">1536d + FTS GIN</text>',
        '<path d="M 290 32 L 310 32" stroke="#38bdf8" stroke-width="1.8"/>',
        '<rect x="314" y="8" width="128" height="48" rx="9" fill="#0d1424" stroke="#8b5cf6" stroke-opacity="0.55"/>',
        '<text x="378" y="30" fill="#f8fafc" font-size="11.5" font-weight="600" text-anchor="middle" font-family="Space Grotesk, sans-serif">Claims &amp; Graph</text>',
        '<text x="378" y="45" fill="#c4b5fd" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">Canonical Nodes</text>',
        '<path d="M 446 32 L 466 32" stroke="#a78bfa" stroke-width="1.8"/>',
        '<rect x="470" y="8" width="128" height="48" rx="9" fill="#0d1424" stroke="#10b981" stroke-opacity="0.55"/>',
        '<text x="534" y="30" fill="#f8fafc" font-size="11.5" font-weight="600" text-anchor="middle" font-family="Space Grotesk, sans-serif">Evidence Check</text>',
        '<text x="534" y="45" fill="#6ee7b7" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">Support / Conflict</text>',
        '<path d="M 602 32 L 622 32" stroke="#10b981" stroke-width="1.8"/>',
        '<rect x="626" y="8" width="132" height="48" rx="9" fill="#102032" stroke="#38bdf8" stroke-opacity="0.7"/>',
        '<text x="692" y="30" fill="#f8fafc" font-size="11.5" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">Cited Findings</text>',
        '<text x="692" y="45" fill="#38bdf8" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">Segment Traceability</text>',
        "</svg>",
    ]
    return "".join(parts)


def load_json_report_safe(path: Path) -> dict[str, Any] | None:
    """Safely load a saved JSON benchmark or dataset artifact without network/DB calls."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_saved_benchmark_summaries() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(day7_keyword_summary, day7_semantic_hybrid_summary)` read directly from disk."""
    kw = load_json_report_safe(_REPORTS_DIR / "day7_keyword_summary.json")
    sem_hyb = load_json_report_safe(_REPORTS_DIR / "day7_semantic_hybrid_summary.json")
    return kw, sem_hyb
