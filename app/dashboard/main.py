"""Streamlit entry point. Only the active section executes."""
import streamlit as st
from pydantic import ValidationError

from app.core import public
from app.dashboard import insights, monitoring, overview, playground
from app.dashboard.api_client import APIClientError
from app.dashboard.ui import navigate, refresh

st.set_page_config(page_title="AgentSentinel", page_icon=":material/shield:", layout="wide")

SECTIONS = {
    "Overview": ("space_dashboard", overview.render),
    "Playground": ("science", playground.render),
    "Monitoring": ("monitor_heart", monitoring.render),
    "Insights": ("lightbulb", insights.render),
}
state = st.session_state
state.setdefault("section", "Overview")
state.setdefault("project", None)
state.setdefault("selected_run", None)
state.setdefault("page", 0)

# Style only our named containers. Native widgets retain keyboard and focus behavior.
st.html("""
<style>
[class*="st-key-card_"] {
    background: #fff; border: 1px solid #dfe5ef; border-radius: 14px;
    padding: 1.1rem 1.25rem; box-shadow: 0 2px 4px #142a5405;
}
.st-key-navigation button {padding: .65rem 1rem; border: 0}
.st-key-navigation button, .st-key-navigation button > div {
    justify-content: flex-start !important; text-align: left;
}
.st-key-navigation button:hover {background: #f3f5fd; color: #4141c7}
.st-key-navigation .st-key-active button {
    background: #eef0ff; color: #4141c7; font-weight: 600;
}
.as-brand {display:flex; align-items:center; gap:11px; padding:0 8px 12px;
    font-weight:700; font-size:21px; color:#172340; letter-spacing:-.6px}
.as-brand::before {
    content:""; width:32px; height:36px; background:#4949d7;
    clip-path:polygon(50% 0, 96% 15%, 96% 46%, 65% 46%, 55% 25%, 40% 61%,
        34% 46%, 4% 46%, 4% 54%, 29% 54%, 40% 79%, 55% 44%, 60% 54%,
        96% 54%, 85% 75%, 50% 100%, 15% 75%, 4% 54%, 4% 15%);
}
h1,h2,h3 {letter-spacing:-.025em}
@media(max-width:700px){[class*="st-key-card_"] {padding:.85rem}}
</style>
""")

with st.sidebar:
    st.html('<div class="as-brand">AgentSentinel</div>')
    st.caption("WORKSPACE")
    with st.container(key="navigation", gap="xsmall"):
        for section, (icon, _) in SECTIONS.items():
            with st.container(key="active" if section == state.section else f"link_{section}"):
                st.button(section, icon=f":material/{icon}:", type="tertiary", width="stretch",
                          key=f"nav_{section}", on_click=navigate, args=(section,))
    st.divider()
    st.button("Refresh data", icon=":material/refresh:", on_click=refresh, width="stretch")
    st.caption("Timestamps and date filters use UTC.")
    if public.budget:
        limits = public.budget.limits
        st.caption(f"Private to this browser session. {limits.hourly} model calls per hour, "
                   f"{limits.daily} shared per UTC day. Tool follow-ups count separately.")

try:
    SECTIONS[state.section][1]()
except APIClientError as error:
    if error.status_code == 404:
        st.warning("This execution is unavailable. Refresh data or choose another run.")
    else:
        st.error(str(error), icon=":material/cloud_off:")
        st.caption("Check that FastAPI is running and AGENTSENTINEL_API_URL is correct, then refresh data.")
except ValidationError:
    st.error("The backend returned an unexpected response. Check the API version and refresh data.")
