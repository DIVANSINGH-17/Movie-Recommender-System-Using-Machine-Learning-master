"""The shared application object and per-visitor session state."""

from __future__ import annotations

import logging

import streamlit as st

from movie_recommender.config import load_settings
from movie_recommender.exceptions import ArtifactNotFoundError, UserNotFoundError
from movie_recommender.log import configure_logging
from movie_recommender.models import User
from movie_recommender.pipeline import build
from movie_recommender.service.factory import Application, create_application

logger = logging.getLogger(__name__)

_TOKEN = "auth_token"
_NEW_TOKEN = "new_token"
_NOTICE = "notice"


@st.cache_resource(show_spinner="Loading the movie catalogue…")
def get_application() -> Application:
    """One application per server process, shared by every visitor.

    If no model has been built yet, build one from whatever data is present. The dataset bundled
    with the repository is enough, so a fresh checkout works without any preparation.
    """
    settings = load_settings()
    configure_logging(settings.log)
    try:
        return create_application(settings)
    except ArtifactNotFoundError:
        logger.info("no model found, building one")
        build(settings)
        return create_application(settings)


def current_user() -> User | None:
    """The signed-in user. Checked on every run, so revoked tokens stop working at once."""
    token = st.session_state.get(_TOKEN)
    if not token:
        return None
    library = get_application().library
    user_id = library.tokens.authenticate(token)
    if user_id is None:
        st.session_state.pop(_TOKEN, None)
        return None
    try:
        return library.users.get(user_id)
    except UserNotFoundError:
        st.session_state.pop(_TOKEN, None)
        return None


def sign_in(token: str) -> bool:
    if get_application().library.tokens.authenticate(token.strip()) is None:
        return False
    st.session_state[_TOKEN] = token.strip()
    return True


def sign_up(name: str) -> User:
    """Create a profile and sign in to it."""
    library = get_application().library
    user = library.users.create(name)
    secret = library.tokens.issue(user.user_id, "web").secret
    st.session_state[_TOKEN] = secret
    st.session_state[_NEW_TOKEN] = secret
    return user


def sign_out() -> None:
    """Forget the session but keep the token valid, since it is the only way back in."""
    for key in (_TOKEN, _NEW_TOKEN):
        st.session_state.pop(key, None)


def unseen_token() -> str | None:
    """A newly created token the user has not confirmed saving."""
    return st.session_state.get(_NEW_TOKEN)


def acknowledge_token() -> None:
    st.session_state.pop(_NEW_TOKEN, None)


def notify(message: str) -> None:
    """Queue a message for the next run; one shown inside a callback would vanish at once."""
    st.session_state[_NOTICE] = message


def show_notice() -> None:
    message = st.session_state.pop(_NOTICE, None)
    if message:
        st.toast(message)
