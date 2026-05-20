import html
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    import markdown as markdown_lib
except Exception:
    markdown_lib = None


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Shieldy AI Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM THEME / CSS
# ============================================================

st.markdown(
    """
    <style>
      :root {
        --shieldy-bg: #07111f;
        --shieldy-card: rgba(15, 23, 42, 0.82);
        --shieldy-card-strong: rgba(15, 23, 42, 0.96);
        --shieldy-border: rgba(148, 163, 184, 0.20);
        --shieldy-border-strong: rgba(65, 214, 223, 0.28);
        --shieldy-text: #eef6ff;
        --shieldy-muted: #9fb2ca;
        --shieldy-accent: #41d6df;
        --shieldy-accent-2: #6d5efc;
        --shieldy-success: #22c55e;
        --shieldy-warning: #f59e0b;
        --shieldy-danger: #ef4444;
      }

      .stApp {
        background:
          radial-gradient(circle at top left, rgba(65, 214, 223, 0.18), transparent 34%),
          radial-gradient(circle at top right, rgba(109, 94, 252, 0.18), transparent 32%),
          linear-gradient(180deg, #07111f 0%, #0b1020 58%, #070b14 100%);
        color: var(--shieldy-text);
      }

      [data-testid="stSidebar"] {
        background:
          linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(7, 17, 31, 0.98));
        border-right: 1px solid var(--shieldy-border);
      }

      [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
      }

      .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1180px;
      }

      .shieldy-shell {
        border: 1px solid var(--shieldy-border);
        background:
          linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(7, 17, 31, 0.78));
        border-radius: 28px;
        padding: 22px 24px;
        box-shadow: 0 24px 72px rgba(0, 0, 0, 0.34);
        backdrop-filter: blur(16px);
      }

      .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        margin-bottom: 18px;
      }

      .hero-left {
        display: flex;
        align-items: center;
        gap: 16px;
      }

      .logo-badge {
        width: 58px;
        height: 58px;
        display: grid;
        place-items: center;
        border-radius: 20px;
        background:
          linear-gradient(135deg, rgba(65, 214, 223, 0.24), rgba(109, 94, 252, 0.22));
        border: 1px solid var(--shieldy-border-strong);
        box-shadow: 0 0 42px rgba(65, 214, 223, 0.16);
        font-size: 28px;
      }

      .hero h1 {
        margin: 0;
        font-size: 2.05rem;
        letter-spacing: -0.045em;
        line-height: 1.05;
      }

      .hero p {
        margin: 6px 0 0 0;
        color: var(--shieldy-muted);
        font-size: 0.98rem;
      }

      .pill-row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        justify-content: flex-end;
      }

      .pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        min-height: 36px;
        padding: 0 13px;
        border-radius: 999px;
        border: 1px solid var(--shieldy-border);
        background: rgba(255,255,255,0.045);
        color: var(--shieldy-muted);
        font-size: 0.88rem;
        white-space: nowrap;
      }

      .pill strong {
        color: var(--shieldy-text);
        font-weight: 650;
      }

      .status-dot {
        width: 9px;
        height: 9px;
        border-radius: 999px;
        background: var(--shieldy-warning);
        box-shadow: 0 0 0 6px rgba(245, 158, 11, 0.12);
      }

      .status-dot.ok {
        background: var(--shieldy-success);
        box-shadow: 0 0 0 6px rgba(34, 197, 94, 0.12);
      }

      .status-dot.bad {
        background: var(--shieldy-danger);
        box-shadow: 0 0 0 6px rgba(239, 68, 68, 0.12);
      }

      .sub-card {
        border: 1px solid var(--shieldy-border);
        border-radius: 22px;
        padding: 16px;
        background: rgba(255,255,255,0.035);
      }

      .upload-card {
        border: 1px dashed rgba(65, 214, 223, 0.36);
        border-radius: 22px;
        padding: 14px 16px;
        background: rgba(65, 214, 223, 0.045);
        margin: 12px 0 18px 0;
      }

      .upload-title {
        font-weight: 700;
        margin-bottom: 3px;
      }

      .upload-hint {
        color: var(--shieldy-muted);
        font-size: 0.9rem;
      }

      .empty-chat {
        border: 1px solid var(--shieldy-border);
        border-radius: 26px;
        padding: 28px;
        background: rgba(255,255,255,0.035);
        text-align: center;
        margin: 12px 0 18px 0;
      }

      .empty-chat h3 {
        margin: 0 0 8px 0;
        font-size: 1.25rem;
      }

      .empty-chat p {
        margin: 0;
        color: var(--shieldy-muted);
      }

      .quick-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-top: 16px;
      }

      .quick-card {
        border: 1px solid var(--shieldy-border);
        border-radius: 18px;
        padding: 13px 14px;
        background: rgba(255,255,255,0.035);
        text-align: left;
        color: var(--shieldy-muted);
        font-size: 0.9rem;
      }

      .quick-card strong {
        display: block;
        color: var(--shieldy-text);
        margin-bottom: 4px;
      }

      .route-caption {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        margin-top: 8px;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(65, 214, 223, 0.08);
        border: 1px solid rgba(65, 214, 223, 0.18);
        color: #a8f3f7;
        font-size: 0.78rem;
      }

      .side-brand {
        border: 1px solid var(--shieldy-border);
        border-radius: 22px;
        background: rgba(255,255,255,0.035);
        padding: 16px;
        margin-bottom: 14px;
      }

      .side-brand h2 {
        margin: 0 0 4px 0;
        font-size: 1.25rem;
        letter-spacing: -0.03em;
      }

      .side-brand p {
        color: var(--shieldy-muted);
        font-size: 0.88rem;
        margin: 0;
      }

      .side-section {
        border: 1px solid var(--shieldy-border);
        border-radius: 20px;
        background: rgba(255,255,255,0.03);
        padding: 14px;
        margin-bottom: 14px;
      }

      .side-section-title {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--shieldy-muted);
        font-weight: 800;
        margin-bottom: 10px;
      }

      div[data-testid="stButton"] > button {
        border-radius: 14px;
        min-height: 42px;
        font-weight: 650;
        border: 1px solid var(--shieldy-border);
        background: rgba(255,255,255,0.055);
        color: var(--shieldy-text);
        transition: transform 180ms ease, border-color 180ms ease, background 180ms ease;
      }

      div[data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        border-color: rgba(65, 214, 223, 0.45);
        background: rgba(65, 214, 223, 0.10);
      }

      div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.22), rgba(109, 94, 252, 0.22));
        border-color: rgba(65, 214, 223, 0.34);
      }

      .stTextInput input, .stTextArea textarea {
        border-radius: 14px;
        border: 1px solid var(--shieldy-border);
        background: rgba(255,255,255,0.055);
        color: var(--shieldy-text);
      }

      [data-testid="stFileUploader"] section {
        border-radius: 18px;
        border-color: rgba(65, 214, 223, 0.30);
        background: rgba(255,255,255,0.035);
      }

      [data-testid="stChatInput"] {
        border-radius: 22px;
      }

      [data-testid="stChatInput"] textarea {
        border-radius: 18px;
        min-height: 52px;
      }

      [data-testid="stChatMessage"] {
        border-radius: 22px;
        padding: 12px 14px;
        background: rgba(255,255,255,0.025);
        border: 1px solid rgba(148,163,184,0.12);
      }

      /* Direction-aware chat rendering */
      .shieldy-message {
        width: 100%;
        line-height: 1.9;
        white-space: normal;
        word-break: break-word;
      }

      .shieldy-message.rtl-message {
        direction: rtl;
        text-align: right;
        unicode-bidi: plaintext;
      }

      .shieldy-message.ltr-message {
        direction: ltr;
        text-align: left;
        unicode-bidi: plaintext;
      }

      .shieldy-message.rtl-message p,
      .shieldy-message.rtl-message h1,
      .shieldy-message.rtl-message h2,
      .shieldy-message.rtl-message h3,
      .shieldy-message.rtl-message h4,
      .shieldy-message.rtl-message h5,
      .shieldy-message.rtl-message h6 {
        text-align: right;
        direction: rtl;
      }

      .shieldy-message.rtl-message ul,
      .shieldy-message.rtl-message ol {
        direction: rtl;
        text-align: right;
        padding-right: 1.6rem;
        padding-left: 0;
        margin-right: 0;
        margin-left: 0;
      }

      .shieldy-message.rtl-message li {
        text-align: right;
        direction: rtl;
        padding-right: 0.2rem;
      }

      .shieldy-message.rtl-message code {
        direction: ltr;
        unicode-bidi: embed;
        display: inline-block;
      }

      .shieldy-message.rtl-message pre,
      .shieldy-message.rtl-message pre code {
        direction: ltr;
        text-align: left;
        unicode-bidi: embed;
        display: block;
      }

      .shieldy-message.rtl-message table {
        direction: rtl;
        text-align: right;
      }

      .shieldy-message.rtl-message blockquote {
        border-right: 4px solid rgba(65, 214, 223, 0.45);
        border-left: 0;
        padding-right: 1rem;
        padding-left: 0;
      }

      /* Make Arabic typing/display in Streamlit chat input behave better */
      [data-testid="stChatInput"] textarea {
        unicode-bidi: plaintext;
        text-align: start;
      }

      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(135deg, rgba(65,214,223,0.07), rgba(109,94,252,0.06));
      }

      .stAlert {
        border-radius: 16px;
      }


      /* Readable code blocks inside chat messages */
      .shieldy-message pre,
      .shieldy-message pre code,
      .stMarkdown pre,
      .stMarkdown pre code {
        background: #07111f !important;
        color: #e8f7ff !important;
        border-radius: 14px !important;
        border: 1px solid rgba(65, 214, 223, 0.28) !important;
        font-size: 0.92rem !important;
        line-height: 1.65 !important;
        direction: ltr !important;
        text-align: left !important;
        unicode-bidi: embed !important;
      }

      .shieldy-message pre,
      .stMarkdown pre {
        padding: 14px 16px !important;
        overflow-x: auto !important;
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.025), 0 12px 28px rgba(0, 0, 0, 0.24) !important;
      }

      .shieldy-message code,
      .stMarkdown code {
        background: rgba(65, 214, 223, 0.12) !important;
        color: #c8fbff !important;
        border: 1px solid rgba(65, 214, 223, 0.20) !important;
        border-radius: 7px !important;
        padding: 0.12rem 0.34rem !important;
        font-size: 0.9em !important;
        direction: ltr !important;
        unicode-bidi: embed !important;
      }

      .shieldy-message pre code,
      .stMarkdown pre code {
        background: transparent !important;
        border: 0 !important;
        padding: 0 !important;
        color: #e8f7ff !important;
      }

      /* Streamlit's internal highlighted code containers and copy button */
      [data-testid="stCodeBlock"],
      [data-testid="stCodeBlock"] pre,
      [data-testid="stCodeBlock"] code {
        background: #07111f !important;
        color: #e8f7ff !important;
      }

      [data-testid="stCodeBlock"] {
        border: 1px solid rgba(65, 214, 223, 0.28) !important;
        border-radius: 14px !important;
        overflow: hidden !important;
      }

      [data-testid="stCodeBlock"] button {
        background: rgba(15, 23, 42, 0.92) !important;
        color: #e8f7ff !important;
        border: 1px solid rgba(65, 214, 223, 0.22) !important;
        border-radius: 9px !important;
      }

      /* Pygments / syntax highlighting colors if Streamlit injects spans */
      .shieldy-message pre span,
      .stMarkdown pre span,
      [data-testid="stCodeBlock"] span {
        color: inherit;
      }



      /* Streamlit chrome cleanup.
         Important: do NOT hide stHeader with display:none.
         In some Streamlit versions the sidebar open/close control lives in the
         header/collapsed control area. Hiding the header can make the sidebar
         impossible to reopen if the browser remembered it as collapsed. */
      header[data-testid="stHeader"] {
        display: block !important;
        background: transparent !important;
        height: 2.75rem !important;
        z-index: 999999 !important;
      }

      footer {
        visibility: hidden;
      }

      #MainMenu {
        visibility: hidden;
      }

      .stDeployButton {
        display: none;
      }

      /* Keep the sidebar toggle visible when the sidebar is collapsed. */
      [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        position: fixed !important;
        top: 0.75rem !important;
        left: 0.75rem !important;
        z-index: 1000000 !important;
        color: #eef6ff !important;
        background: rgba(15, 23, 42, 0.88) !important;
        border: 1px solid rgba(65, 214, 223, 0.28) !important;
        border-radius: 12px !important;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.26) !important;
      }

      [data-testid="collapsedControl"] button,
      [data-testid="collapsedControl"] svg {
        color: #eef6ff !important;
        fill: #eef6ff !important;
      }

      /* Make the main app start neatly while keeping the sidebar control alive. */
      .main .block-container {
        padding-top: 1rem;
      }

      /* Professional chat input */
      [data-testid="stChatInput"] {
        background: transparent;
        border-top: 1px solid rgba(148, 163, 184, 0.12);
        padding-top: 12px;
      }

      [data-testid="stChatInput"] > div {
        background: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 20px !important;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.22);
      }

      [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: #eef6ff !important;
      }

      [data-testid="stChatInput"] textarea::placeholder {
        color: rgba(159, 178, 202, 0.8) !important;
      }

      [data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.28), rgba(109, 94, 252, 0.28)) !important;
        border-radius: 14px !important;
        color: #eef6ff !important;
      }

      /* Cleaner file uploader */
      [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 22px;
        padding: 10px 12px;
      }

      [data-testid="stFileUploader"] section {
        min-height: 70px;
        border: 1px dashed rgba(65, 214, 223, 0.32) !important;
        background: rgba(7, 17, 31, 0.48) !important;
      }

      [data-testid="stFileUploader"] button {
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.18), rgba(109, 94, 252, 0.18)) !important;
        color: #eef6ff !important;
        border: 1px solid rgba(65, 214, 223, 0.24) !important;
        border-radius: 12px !important;
      }

      /* Fix light blocks that may appear inside dark UI */
      .stInfo {
        background: rgba(6, 31, 64, 0.72) !important;
        border: 1px solid rgba(65, 214, 223, 0.16) !important;
        border-radius: 16px !important;
        color: #bfefff !important;
      }

      [data-testid="stAlert"] {
        border-radius: 16px !important;
      }

      /* Better spacing around the bottom composer */
      div[data-testid="stVerticalBlock"] > div:has([data-testid="stChatInput"]) {
        padding-bottom: 10px;
      }


      /* Remove any light bottom dock from Streamlit chat_input */
      [data-testid="stBottomBlockContainer"],
      [data-testid="stBottom"],
      .stBottom {
        display: none !important;
        background: transparent !important;
      }

      /* Professional custom composer */
      .composer-card {
        margin-top: 18px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        background:
          linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(7, 17, 31, 0.92));
        border-radius: 26px;
        padding: 14px;
        box-shadow: 0 22px 70px rgba(0, 0, 0, 0.28);
      }

      .composer-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 10px;
        color: rgba(238, 246, 255, 0.86);
        font-size: 0.92rem;
        font-weight: 700;
      }

      .composer-hint {
        color: rgba(159, 178, 202, 0.86);
        font-size: 0.82rem;
        font-weight: 500;
      }

      .composer-card textarea {
        border-radius: 18px !important;
        min-height: 86px !important;
        background: rgba(255, 255, 255, 0.045) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        color: #eef6ff !important;
        resize: vertical !important;
      }

      .composer-card textarea::placeholder {
        color: rgba(159, 178, 202, 0.72) !important;
      }

      .composer-card div[data-testid="stButton"] > button {
        min-height: 54px;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.30), rgba(109, 94, 252, 0.32));
        border: 1px solid rgba(65, 214, 223, 0.32);
        box-shadow: 0 16px 40px rgba(65, 214, 223, 0.10);
      }

      .upload-mini {
        border: 1px solid rgba(65, 214, 223, 0.16);
        border-radius: 22px;
        padding: 12px 14px;
        background: rgba(65, 214, 223, 0.045);
        margin-top: 10px;
      }

      .chat-zone {
        margin-top: 18px;
        border: 1px solid rgba(148, 163, 184, 0.12);
        background: rgba(7, 17, 31, 0.26);
        border-radius: 26px;
        padding: 14px;
      }

      .chat-zone-title {
        color: rgba(159, 178, 202, 0.8);
        font-size: 0.82rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 18px 0 10px 0;
        font-weight: 800;
      }

      /* The real Streamlit container that follows the Conversation title. */
      .chat-zone-title + div [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 26px;
        border-color: rgba(148, 163, 184, 0.14);
        background: rgba(7, 17, 31, 0.20);
      }

      /* Make text inputs in sidebar readable */
      [data-testid="stSidebar"] input {
        background: rgba(255,255,255,0.06) !important;
        color: #eef6ff !important;
        border-color: rgba(148, 163, 184, 0.22) !important;
      }

      [data-testid="stSidebar"] input::placeholder {
        color: rgba(159, 178, 202, 0.60) !important;
      }


      /* Strong BaseWeb input styling for Streamlit sidebar text inputs */
      [data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"],
      [data-testid="stSidebar"] div[data-baseweb="input"],
      [data-testid="stSidebar"] .stTextInput div[data-baseweb="input"] {
        background: rgba(15, 23, 42, 0.78) !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 16px !important;
        box-shadow: none !important;
      }

      [data-testid="stSidebar"] [data-testid="stTextInput"] input,
      [data-testid="stSidebar"] div[data-baseweb="input"] input,
      [data-testid="stSidebar"] .stTextInput input {
        background: transparent !important;
        color: #eef6ff !important;
        -webkit-text-fill-color: #eef6ff !important;
        caret-color: #41d6df !important;
      }

      [data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder,
      [data-testid="stSidebar"] div[data-baseweb="input"] input::placeholder,
      [data-testid="stSidebar"] .stTextInput input::placeholder {
        color: rgba(159, 178, 202, 0.72) !important;
        -webkit-text-fill-color: rgba(159, 178, 202, 0.72) !important;
      }

      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] .stTextInput label,
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color: rgba(159, 178, 202, 0.92) !important;
      }

      /* Better dark scroll bar on sidebar */
      [data-testid="stSidebar"] ::-webkit-scrollbar {
        width: 8px;
      }

      [data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
      }


      /* FINAL FIX: readable sidebar input fields */
      [data-testid="stSidebar"] div[data-baseweb="input"] {
        background: #ffffff !important;
        border: 1px solid rgba(148, 163, 184, 0.40) !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.12) !important;
      }

      [data-testid="stSidebar"] div[data-baseweb="input"] input {
        background: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        caret-color: #06b6d4 !important;
        font-weight: 600 !important;
      }

      [data-testid="stSidebar"] div[data-baseweb="input"] input::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
      }

      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: rgba(191, 219, 254, 0.96) !important;
        font-weight: 700 !important;
      }


      /* FINAL FIX: readable main chat textarea */
      textarea,
      textarea[aria-label="Message"],
      div[data-baseweb="textarea"] textarea,
      [data-testid="stTextArea"] textarea {
        background: #0f172a !important;
        color: #eef6ff !important;
        -webkit-text-fill-color: #eef6ff !important;
        caret-color: #41d6df !important;
        border: 1px solid rgba(65, 214, 223, 0.28) !important;
        border-radius: 18px !important;
        font-weight: 600 !important;
      }

      textarea::placeholder,
      div[data-baseweb="textarea"] textarea::placeholder,
      [data-testid="stTextArea"] textarea::placeholder {
        color: rgba(159, 178, 202, 0.82) !important;
        -webkit-text-fill-color: rgba(159, 178, 202, 0.82) !important;
        opacity: 1 !important;
      }

      div[data-baseweb="textarea"],
      [data-testid="stTextArea"] div[data-baseweb="textarea"] {
        background: #0f172a !important;
        border-radius: 18px !important;
      }

      div[data-baseweb="textarea"] > div {
        background: #0f172a !important;
        border-radius: 18px !important;
      }

      .composer-card textarea {
        background: #0f172a !important;
        color: #eef6ff !important;
        -webkit-text-fill-color: #eef6ff !important;
      }

      .composer-card textarea::selection {
        background: rgba(65, 214, 223, 0.36) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
      }


      /* FINAL SIDEBAR TEXT VISIBILITY FIX */
      .side-brand h2,
      [data-testid="stSidebar"] .side-brand h2 {
        color: #eef6ff !important;
        opacity: 1 !important;
        font-weight: 800 !important;
        text-shadow: 0 1px 10px rgba(65, 214, 223, 0.12);
      }

      .side-brand p,
      [data-testid="stSidebar"] .side-brand p {
        color: #b7d4ff !important;
        opacity: 1 !important;
      }

      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] div {
        opacity: 1;
      }

      .rag-helper {
        color: #b7d4ff !important;
        opacity: 1 !important;
        font-size: 0.93rem;
        line-height: 1.65;
        margin: 0 0 14px 0;
      }

      .rag-helper code {
        color: #0f172a !important;
        background: #c7f9e8 !important;
        border-radius: 8px;
        padding: 3px 7px;
        font-weight: 800;
      }

      /* Make sidebar captions readable if Streamlit renders any caption text */
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
      [data-testid="stSidebar"] .stCaption,
      [data-testid="stSidebar"] small {
        color: #b7d4ff !important;
        opacity: 1 !important;
      }

      /* Better text selection colors */
      ::selection {
        background: rgba(65, 214, 223, 0.35);
        color: #ffffff;
      }


      /* HERO LOGO ALIGNMENT FIX */
      .hero-left {
        align-items: flex-start !important;
      }

      .hero-left .logo-badge {
        margin-top: 2px !important;
        flex: 0 0 58px !important;
      }

      .hero-left > div:last-child {
        padding-top: 0 !important;
      }

      .hero h1 {
        line-height: 1.02 !important;
        margin-top: 0 !important;
      }

      .hero p {
        margin-top: 10px !important;
      }


      /* TOP SPACING FIX */
      .block-container {
        padding-top: 2.1rem !important;
      }

      .shieldy-shell {
        margin-top: 14px !important;
      }

      .hero {
        margin-top: 18px !important;
      }

      /* Keep logo aligned while giving the hero breathing room */
      .hero-left .logo-badge {
        margin-top: 4px !important;
      }


      /* SIMPLIFIED COMPOSER */
      .simple-composer {
        margin-top: 18px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: rgba(7, 17, 31, 0.62);
        border-radius: 24px;
        padding: 14px;
        box-shadow: 0 18px 55px rgba(0, 0, 0, 0.20);
      }

      .simple-composer-title {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 10px;
        color: #eef6ff;
        font-size: 0.92rem;
        font-weight: 800;
      }

      .simple-composer-title span:last-child {
        color: rgba(159, 178, 202, 0.82);
        font-size: 0.78rem;
        font-weight: 600;
      }

      .simple-composer textarea {
        min-height: 72px !important;
        background: #0f172a !important;
        color: #eef6ff !important;
        -webkit-text-fill-color: #eef6ff !important;
        border: 1px solid rgba(65, 214, 223, 0.20) !important;
        border-radius: 18px !important;
      }

      .simple-composer div[data-testid="stButton"] > button {
        min-height: 46px !important;
        border-radius: 16px !important;
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.28), rgba(109, 94, 252, 0.30)) !important;
        border: 1px solid rgba(65, 214, 223, 0.30) !important;
        color: #eef6ff !important;
        font-weight: 800 !important;
      }

      .simple-note {
        margin-top: 8px;
        color: rgba(159, 178, 202, 0.82);
        font-size: 0.82rem;
      }

      .stExpander {
        border: 1px solid rgba(148, 163, 184, 0.12) !important;
        border-radius: 16px !important;
        background: rgba(255, 255, 255, 0.025) !important;
      }

      .stExpander details summary {
        color: #b7d4ff !important;
        font-weight: 700 !important;
      }


      /* INLINE ACTION ROW: upload beside send */
      .inline-actions-note {
        margin-top: 10px;
        color: rgba(159, 178, 202, 0.82);
        font-size: 0.82rem;
      }

      .inline-upload-row [data-testid="stFileUploader"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
      }

      .inline-upload-row [data-testid="stFileUploader"] section {
        min-height: auto !important;
        padding: 0 !important;
        border: none !important;
        background: transparent !important;
      }

      .inline-upload-row [data-testid="stFileUploader"] button {
        min-height: 46px !important;
        border-radius: 16px !important;
        background: rgba(15, 23, 42, 0.95) !important;
        border: 1px solid rgba(65, 214, 223, 0.30) !important;
        color: #eef6ff !important;
        font-weight: 700 !important;
      }

      .inline-upload-row [data-testid="stFileUploaderDropzoneInstructions"],
      .inline-upload-row small,
      .inline-upload-row [data-testid="stFileUploaderFileData"] small {
        color: rgba(159, 178, 202, 0.72) !important;
      }

      .send-inline-btn div[data-testid="stButton"] > button {
        min-height: 46px !important;
        border-radius: 16px !important;
        background: linear-gradient(135deg, rgba(65, 214, 223, 0.28), rgba(109, 94, 252, 0.30)) !important;
        border: 1px solid rgba(65, 214, 223, 0.30) !important;
        color: #eef6ff !important;
        font-weight: 800 !important;
      }

      .selected-image-chip {
        margin-top: 10px;
        display: inline-block;
        color: #bfefff;
        background: rgba(65, 214, 223, 0.10);
        border: 1px solid rgba(65, 214, 223, 0.18);
        border-radius: 999px;
        padding: 8px 12px;
        font-size: 0.84rem;
        font-weight: 700;
      }


      /* V14 FINAL FIX: readable chat message text */
      [data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.72) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 22px !important;
      }

      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] div:not(.route-caption) {
        color: #eef6ff !important;
        -webkit-text-fill-color: #eef6ff !important;
        opacity: 1 !important;
      }

      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] b {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
      }

      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
        color: #bff7ff !important;
        -webkit-text-fill-color: #bff7ff !important;
        background: rgba(65, 214, 223, 0.10) !important;
        border: 1px solid rgba(65, 214, 223, 0.16) !important;
        border-radius: 7px !important;
        padding: 2px 6px !important;
      }

      [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"],
      [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
        color: #0f172a !important;
      }

      .route-caption {
        color: #a8f3f7 !important;
        -webkit-text-fill-color: #a8f3f7 !important;
        opacity: 1 !important;
      }

      @media (max-width: 900px) {
        .hero {
          align-items: flex-start;
          flex-direction: column;
        }
        .pill-row {
          justify-content: flex-start;
        }
        .quick-grid {
          grid-template-columns: 1fr;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONFIG
# ============================================================

DEFAULT_API_BASE = os.getenv("UI_DEFAULT_API_URL", "http://127.0.0.1:8000")


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = f"shieldy-chat-{int(time.time())}"
    if "api_base" not in st.session_state:
        st.session_state.api_base = DEFAULT_API_BASE
    if "backend_ok" not in st.session_state:
        st.session_state.backend_ok = None
    if "memory_ok" not in st.session_state:
        st.session_state.memory_ok = None
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = None
    if "last_status" not in st.session_state:
        st.session_state.last_status = None
    if "last_memory_status" not in st.session_state:
        st.session_state.last_memory_status = None
    if "last_answer" not in st.session_state:
        st.session_state.last_answer = ""
    if "rag_label" not in st.session_state:
        st.session_state.rag_label = "Unknown"
    if "rag_meta" not in st.session_state:
        st.session_state.rag_meta = {}
    if "force_long_path" not in st.session_state:
        st.session_state.force_long_path = False


# ============================================================
# DIRECTION-AWARE MESSAGE RENDERING
# ============================================================

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def has_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text or ""))


def message_direction(text: str) -> str:
    # Any Arabic in the message means RTL display.
    # English technical terms inside Arabic, like Open API/JWT/RAG, remain readable.
    return "rtl" if has_arabic(text) else "ltr"


def markdown_to_safe_html(content: str) -> str:
    """
    Kept only for backward compatibility with older imports.
    The Streamlit UI now renders backend answers as raw Markdown, like index.html,
    instead of escaping them into HTML entities such as &#x27; and &quot;.
    """
    return html.unescape(str(content or ""))


def _streamlit_markdown(content: str, target=None) -> None:
    """
    Render exactly the text/Markdown returned by the backend.

    Why this matches index.html better:
    - No html.escape() before rendering.
    - No manual Markdown-to-HTML conversion.
    - Code fences stay as real Markdown code fences.
    - Apostrophes/quotes do not become &#x27; or &quot;.
    """
    text = html.unescape(str(content or ""))
    if target is None:
        st.markdown(text)
    else:
        target.markdown(text)


def render_message(content: str, target=None) -> None:
    _streamlit_markdown(content, target=target)

init_state()


# ============================================================
# BACKEND HELPERS
# ============================================================

def api_url(path: str) -> str:
    base = st.session_state.api_base.rstrip("/")
    return f"{base}{path}"


def get_json(path: str, timeout: int = 30) -> Dict[str, Any]:
    response = requests.get(api_url(path), timeout=timeout)
    response.raise_for_status()
    return response.json()


def post_json(path: str, payload: Dict[str, Any], timeout: int = 600) -> requests.Response:
    response = requests.post(api_url(path), json=payload, timeout=timeout, stream=True)
    response.raise_for_status()
    return response


def post_form(path: str, data: Dict[str, str], files: Dict[str, Any], timeout: int = 600) -> requests.Response:
    response = requests.post(api_url(path), data=data, files=files, timeout=timeout, stream=True)
    response.raise_for_status()
    return response


def normalize_stream_value(value: Any) -> str:
    """
    Convert streamed JSON values to display text without producing [object Object].
    Some model/provider wrappers may return nested lists/dicts; index.html often
    stringifies these differently, but Streamlit must keep the final text clean.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return html.unescape(value)
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            piece = normalize_stream_value(item)
            if piece:
                parts.append(piece)
        return "\n".join(parts)
    if isinstance(value, dict):
        for key in ("text", "content", "answer", "message", "output"):
            if key in value:
                return normalize_stream_value(value.get(key))
        # Last resort: readable JSON, never JavaScript-style [object Object].
        return json.dumps(value, ensure_ascii=False, indent=2)
    return html.unescape(str(value))


def parse_streaming_response(response: requests.Response, placeholder=None) -> Tuple[str, str]:
    """
    Backend streams NDJSON, the same stream consumed by index.html:
    {"type": "chunk", "content": "..."}
    {"type": "done", "answer": "...", "route": "..."}

    Streamlit should display the final backend answer exactly as Markdown,
    not as escaped HTML and not as [object Object].
    """
    accumulated = ""
    final_answer = ""
    final_route = "unknown"
    last_render = 0.0

    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue

        line = raw_line.strip()
        if not line:
            continue

        try:
            payload = json.loads(line)
        except Exception:
            accumulated += html.unescape(line)
            continue

        event_type = payload.get("type")

        if event_type == "chunk":
            accumulated += normalize_stream_value(payload.get("content", ""))
            now = time.time()
            if placeholder is not None and now - last_render > 0.05:
                render_message(accumulated + "▌", target=placeholder)
                last_render = now

        elif event_type == "done":
            final_answer = normalize_stream_value(payload.get("answer")) or accumulated or ""
            final_route = normalize_stream_value(payload.get("route")) or final_route

        elif event_type == "error":
            detail = normalize_stream_value(payload.get("detail") or payload.get("content"))
            raise RuntimeError(detail or "Streaming failed")

        # Match index.html behavior: ignore status/meta for the chat body.

    return final_answer or accumulated or "No response received.", final_route

def build_history_payload() -> List[Dict[str, str]]:
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]


def send_text_message(question: str, placeholder=None, force_long_path: bool = False) -> Tuple[str, str]:
    # Keep this payload aligned with the FastAPI ChatRequest used by index.html.
    # This makes routing, memory, follow-ups, and regenerated context behave the same.
    payload = {
        "question": question,
        "chat_id": st.session_state.chat_id,
        "chat_history": build_history_payload(),
        "regenerate": False,
        "previous_answer": st.session_state.get("last_answer", "") or "",
        "variation_seed": 0,
        "force_long_path": bool(force_long_path),
    }
    endpoint = "/chat/stream/long" if force_long_path else "/chat/stream"
    response = post_json(endpoint, payload)
    return parse_streaming_response(response, placeholder=placeholder)

def send_vision_message(question: str, uploaded_image, placeholder=None) -> Tuple[str, str]:
    """
    Send image uploads to the dedicated FastAPI vision endpoint.

    The backend expects multipart/form-data at /chat/stream/vision:
    - image: UploadFile
    - question: Form string
    - chat_id: Form string
    - chat_history: Form JSON string

    Sending base64 JSON to /chat/stream makes the backend treat the request as
    normal text, so it routes to direct_answer and says it cannot view images.
    """
    image_bytes = uploaded_image.getvalue()
    mime = uploaded_image.type or "image/png"
    filename = uploaded_image.name or "uploaded_image.png"

    data = {
        "question": question or "Analyze this image.",
        "chat_id": st.session_state.chat_id,
        "chat_history": json.dumps(build_history_payload(), ensure_ascii=False),
        "regenerate": "false",
        "previous_answer": st.session_state.get("last_answer", "") or "",
        "variation_seed": "0",
    }
    files = {
        "image": (filename, image_bytes, mime),
    }

    response = post_form("/chat/stream/vision", data=data, files=files)
    return parse_streaming_response(response, placeholder=placeholder)

def build_rag_index() -> Dict[str, Any]:
    """
    Rebuild the RAG index.

    Try all known backend endpoint names and report every failure. The previous
    version only showed the last error, so a real /build-index failure could be
    hidden behind a later /rag/rebuild 405.
    """
    errors: List[str] = []

    for endpoint in ("/build-index", "/rag/rebuild", "/rag/build"):
        url = api_url(endpoint)

        try:
            response = requests.post(url, timeout=600)

            if response.status_code in {404, 405}:
                errors.append(f"{endpoint}: HTTP {response.status_code} - {response.text[:300]}")
                continue

            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict):
                return payload

            return {"ok": True, "meta": payload}

        except requests.exceptions.RequestException as exc:
            detail = ""
            response = getattr(exc, "response", None)
            if response is not None:
                try:
                    detail = response.text[:500]
                except Exception:
                    detail = ""
            errors.append(f"{endpoint}: {exc}{' | ' + detail if detail else ''}")

        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")

    raise RuntimeError(
        "RAG build failed on all known endpoints.\n\n"
        + "\n".join(errors)
        + "\n\nCheck that FastAPI is running from the patched api.py and that the embedding/vectorstore dependencies are working."
    )


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value or 0)
    except Exception:
        return default


def _extract_rag_meta(payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """
    Normalize the different RAG status shapes returned by older/newer API versions.

    Supported examples:
    - {"index_ready": true, "meta": {"chunks_count": 4698, "files_count": 9}}
    - {"rag": {"chunks": 4698, "files": 9}}
    - {"status": {"index_ready": true, "chunks_count": 4698}}
    - direct rag_status(): {"index_ready": true, "meta": {...}}
    """
    if not isinstance(payload, dict):
        return False, {}, "Invalid status payload"

    candidates = [
        payload,
        payload.get("rag") if isinstance(payload.get("rag"), dict) else {},
        payload.get("status") if isinstance(payload.get("status"), dict) else {},
        payload.get("meta") if isinstance(payload.get("meta"), dict) else {},
    ]

    merged: Dict[str, Any] = {}
    for item in candidates:
        if isinstance(item, dict):
            merged.update(item)
            meta = item.get("meta")
            if isinstance(meta, dict):
                merged.update(meta)

    chunks = (
        _to_int(merged.get("chunks_count"))
        or _to_int(merged.get("chunks"))
        or _to_int(merged.get("chunk_count"))
    )
    files = (
        _to_int(merged.get("files_count"))
        or _to_int(merged.get("files"))
        or _to_int(merged.get("file_count"))
    )

    ready_flag = any(
        bool(merged.get(key))
        for key in ("index_ready", "ready", "valid", "ok")
    )

    # If meta says chunks exist, show Ready even if the API did not expose a top-level flag.
    ready = bool(ready_flag or chunks > 0)

    label_parts = []
    if files:
        label_parts.append(f"{files} files")
    if chunks:
        label_parts.append(f"{chunks} chunks")
    label = " · ".join(label_parts) if label_parts else ("Ready" if ready else "Not built")

    return ready, {"files_count": files, "chunks_count": chunks, **merged}, label


def refresh_backend_status(show_errors: bool = False) -> None:
    try:
        status = get_json("/status")
        st.session_state.last_status = status
        st.session_state.backend_ok = True

        ready, meta, label = _extract_rag_meta(status)
        st.session_state.index_ready = ready
        st.session_state.rag_label = label
        st.session_state.rag_meta = meta

    except Exception as exc:
        st.session_state.backend_ok = False
        st.session_state.index_ready = False
        st.session_state.rag_label = "Status error"
        st.session_state.last_status = {"error": str(exc)}
        if show_errors:
            st.error(f"Backend status failed: {exc}")


def refresh_memory_status(show_errors: bool = False) -> None:
    try:
        memory_status = get_json("/memory/status")
        st.session_state.last_memory_status = memory_status
        memory_block = memory_status.get("memory", memory_status)

        item_count = _to_int(memory_block.get("items"))
        persistent = bool(
            memory_block.get("persistent_memory")
            or memory_block.get("status") in {"ready", "ok"}
            or item_count >= 0
        )

        st.session_state.memory_ok = persistent
        st.session_state.memory_label = f"{item_count} memories" if item_count else "Persistent"

    except Exception as exc:
        # Backward compatibility: older FastAPI builds may not expose
        # /memory/status even though local/session memory still works.
        try:
            fallback_status = get_json("/status")
            st.session_state.memory_ok = True
            st.session_state.memory_label = "Available"
            st.session_state.last_memory_status = {
                "warning": "/memory/status is not exposed by this backend. Showing fallback memory availability.",
                "backend_status": fallback_status,
            }
        except Exception:
            st.session_state.memory_ok = False
            st.session_state.memory_label = "Unknown"
            st.session_state.last_memory_status = {"error": str(exc)}
            if show_errors:
                st.error(f"Memory status failed: {exc}")


# Initial lightweight checks.
if st.session_state.backend_ok is None:
    refresh_backend_status(show_errors=False)
if st.session_state.memory_ok is None:
    refresh_memory_status(show_errors=False)


def status_dot(value: Optional[bool]) -> str:
    if value is True:
        return '<span class="status-dot ok"></span>'
    if value is False:
        return '<span class="status-dot bad"></span>'
    return '<span class="status-dot"></span>'


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
          <h2>🛡️ Shieldy</h2>
          <p>Multi-agent cybersecurity assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown('<div class="side-section-title">Connection</div>', unsafe_allow_html=True)
        st.session_state.api_base = st.text_input(
            "Backend URL",
            value=st.session_state.api_base,
            label_visibility="collapsed",
            placeholder="http://127.0.0.1:8000",
        )

        st.session_state.chat_id = st.text_input(
            "Chat ID",
            value=st.session_state.chat_id,
            help="Use the same Chat ID to test persistent memory after restarting the backend.",
        )

        col_status, col_memory = st.columns(2)
        with col_status:
            if st.button("Status", use_container_width=True):
                refresh_backend_status(show_errors=True)
        with col_memory:
            if st.button("Memory", use_container_width=True):
                refresh_memory_status(show_errors=True)

        st.markdown(
            f"""
            <div class="pill" style="margin-top: 10px; width: 100%; justify-content: center;">
              {status_dot(st.session_state.backend_ok)} <strong>Backend</strong>
            </div>
            <div class="pill" style="margin-top: 8px; width: 100%; justify-content: center;">
              {status_dot(st.session_state.memory_ok)} <strong>Persistent Memory</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.markdown('<div class="side-section-title">RAG Knowledge Base</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="rag-helper">Add files to <code>data/raw_pdfs</code>, then build the index.</p>',
        unsafe_allow_html=True,
    )

    build_col, view_col = st.columns([1.25, 1])
    with build_col:
        if st.button("Build Index", type="primary", use_container_width=True):
            with st.spinner("Building RAG index..."):
                try:
                    result = build_rag_index()
                    st.success("Index built.")
                    st.session_state.last_status = result
                    refresh_backend_status(show_errors=False)
                    with st.expander("Build result", expanded=False):
                        st.json(result)
                except Exception as exc:
                    st.error(f"Build failed: {exc}")
                    st.info("Make sure the local embedding dependencies are installed and the files exist in data/raw_pdfs.")

    with view_col:
        if st.button("View", use_container_width=True):
            refresh_backend_status(show_errors=True)
            if st.session_state.last_status:
                with st.expander("RAG status", expanded=True):
                    st.write("Normalized RAG meta")
                    st.json(st.session_state.get("rag_meta", {}))
                    st.write("Raw backend status")
                    st.json(st.session_state.last_status)

    st.markdown("---")

    st.markdown('<div class="side-section-title">Routing Mode</div>', unsafe_allow_html=True)
    st.session_state.force_long_path = st.checkbox(
        "Force Long Path / LangGraph",
        value=bool(st.session_state.get("force_long_path", False)),
        help="Turn this on to bypass Fast Route and test the full LangGraph workflow from the UI.",
    )
    st.caption("OFF = normal Fast Route. ON = full LangGraph Long Path; route label starts with long_path:")

    st.markdown("---")

    st.markdown('<div class="side-section-title">Session Tools</div>', unsafe_allow_html=True)

    clear_col, new_col = st.columns(2)
    with clear_col:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_answer = ""
            st.rerun()

    with new_col:
        if st.button("New ID", use_container_width=True):
            st.session_state.chat_id = f"shieldy-chat-{int(time.time())}"
            st.session_state.messages = []
            st.session_state.last_answer = ""
            st.rerun()

    with st.expander("Debug info", expanded=False):
        st.write("Backend status")
        st.json(st.session_state.last_status or {})
        st.write("Memory status")
        st.json(st.session_state.last_memory_status or {})


# ============================================================
# MAIN UI
# ============================================================

st.markdown('<div class="shieldy-shell">', unsafe_allow_html=True)

index_label = st.session_state.get("rag_label") or ("Ready" if st.session_state.index_ready else "Not built")
backend_label = "Online" if st.session_state.backend_ok else "Offline"
memory_label = st.session_state.get("memory_label") or ("Persistent" if st.session_state.memory_ok else "Unknown")

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-left">
        <div class="logo-badge">🛡️</div>
        <div>
          <h1>Shieldy AI Assistant</h1>
          <p>Professional multi-agent chatbot for cybersecurity, documents, image analysis, reports, and memory-aware follow-ups.</p>
        </div>
      </div>
      <div class="pill-row">
        <div class="pill">{status_dot(st.session_state.backend_ok)} <strong>{backend_label}</strong></div>
        <div class="pill">{status_dot(st.session_state.memory_ok)} <strong>{memory_label}</strong></div>
        <div class="pill">{status_dot(st.session_state.index_ready)} <strong>RAG: {index_label}</strong></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="quick-grid">
      <div class="quick-card"><strong>Vision</strong>Upload an image and ask questions about it.</div>
      <div class="quick-card"><strong>RAG</strong>Build an index and ask from local documents.</div>
      <div class="quick-card"><strong>Memory</strong>Use the same Chat ID to continue context after restart.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)


# Chat area.
# Use a real Streamlit container instead of an opened raw HTML <div>.
# Raw HTML wrappers do not reliably contain Streamlit widgets, which caused an
# empty "Conversation" panel to appear above the actual chat messages.
st.markdown('<div class="chat-zone-title">Conversation</div>', unsafe_allow_html=True)

with st.container(border=True):
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="empty-chat">
              <h3>Start a professional AI chat</h3>
              <p>Ask a cybersecurity question, upload an image, or build a RAG index from the sidebar.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        avatar = "👤" if msg.get("role") == "user" else "🛡️"
        with st.chat_message(msg["role"], avatar=avatar):
            render_message(msg["content"])
            if msg.get("route"):
                st.markdown(
                    f'<div class="route-caption">route: {msg["route"]}</div>',
                    unsafe_allow_html=True,
                )

    # This slot is created inside the real conversation container.
    # Live user/assistant messages now appear in the chat area, above the composer.
    live_turn_slot = st.empty()

# Simple professional composer.
st.markdown(
    """
    <div class="simple-composer">
      <div class="simple-composer-title">
        <span>Message Shieldy</span>
        <span>Text by default · Long Path toggle is in sidebar</span>
      </div>
    """,
    unsafe_allow_html=True,
)

with st.form("shieldy_message_form", clear_on_submit=True):
    question = st.text_area(
        "Message",
        placeholder="Ask Shieldy anything...",
        label_visibility="collapsed",
        height=78,
    )

    st.markdown('<div class="inline-upload-row">', unsafe_allow_html=True)
    action_left, action_right = st.columns([3.2, 1])
    with action_left:
        uploaded_image = st.file_uploader(
            "Upload image",
            type=["png", "jpg", "jpeg", "webp", "gif"],
            accept_multiple_files=False,
            help="Use this only when your question needs image analysis.",
            label_visibility="collapsed",
        )
    with action_right:
        st.markdown('<div class="send-inline-btn">', unsafe_allow_html=True)
        submitted = st.form_submit_button("Send", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_image is not None:
        st.markdown(
            f'<div class="selected-image-chip">Attached image: {uploaded_image.name}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="inline-actions-note">Keep the same Chat ID to continue memory after restarting the backend.</div>',
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)

if submitted and (question.strip() or uploaded_image is not None):
    # Allow image-only submissions by falling back to a clear default prompt.
    # Without this, clicking Send with only an uploaded image did nothing because
    # the old condition required non-empty text.
    question_text = question.strip() or "Analyze this image."

    display_question = question_text
    if uploaded_image is not None:
        display_question = f"{question_text}\n\n[Image: {uploaded_image.name}]"

    # Add the user message immediately so the request history is correct.
    st.session_state.messages.append({"role": "user", "content": display_question})

    # Render the live turn in the conversation slot above the composer.
    with live_turn_slot.container():
        with st.chat_message("user", avatar="👤"):
            render_message(display_question)

        with st.chat_message("assistant", avatar="🛡️"):
            placeholder = st.empty()
            route_placeholder = st.empty()

            try:
                with st.spinner("Shieldy is thinking..."):
                    if uploaded_image is not None:
                        answer, route = send_vision_message(question_text, uploaded_image, placeholder=placeholder)
                    else:
                        answer, route = send_text_message(
                            question_text,
                            placeholder=placeholder,
                            force_long_path=bool(st.session_state.get("force_long_path", False)),
                        )

                render_message(answer, target=placeholder)
                route_placeholder.markdown(
                    f'<div class="route-caption">route: {route}</div>',
                    unsafe_allow_html=True,
                )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "route": route}
                )
                st.session_state.last_answer = answer

                # Refresh memory indicator after a successful turn.
                refresh_memory_status(show_errors=False)

            except Exception as exc:
                error_text = f"Error: {exc}"
                placeholder.error(error_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_text, "route": "error"}
                )

    st.rerun()
