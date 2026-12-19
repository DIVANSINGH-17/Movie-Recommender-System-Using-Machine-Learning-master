"""Picking a film for several people."""

from __future__ import annotations

import streamlit as st

from movie_recommender.models import User
from movie_recommender.personal.group import GroupStrategy
from movie_recommender.ui import cards, state
from movie_recommender.ui.filters import recommendation_options

STRATEGIES = {
    GroupStrategy.FAIR: "Something everyone likes about equally",
    GroupStrategy.AVERAGE: "The highest total enjoyment",
    GroupStrategy.LEAST_MISERY: "Nobody is unhappy",
}
MAX_GUESTS = 9


def render() -> None:
    st.title("Watch together")
    user = state.current_user()
    if user is None:
        st.info("Sign in from the sidebar, then add the people you are watching with.")
        return
    members = [user, *_guests(user)]
    if len(members) < 2:
        st.caption("Add at least one other person by entering their sign-in key.")
        return

    app = state.get_application()
    strategy = st.radio("Aim for", list(STRATEGIES), format_func=STRATEGIES.__getitem__)
    request = recommendation_options(app.recommendations.engine.catalog, "together", 6)
    items = app.recommendations.for_group([m.user_id for m in members], request, strategy)
    if not items:
        st.info("Nothing suits everyone with these filters.")
        return
    cards.recommendation_grid([item.recommendation for item in items], user, "together")
    with st.expander("How well each film suits each person"):
        st.dataframe(
            [
                {
                    "Film": item.recommendation.movie.label,
                    **{
                        member.name: score
                        for member, score in zip(members, item.member_scores, strict=True)
                    },
                }
                for item in items
            ],
            hide_index=True,
            column_config={
                member.name: st.column_config.ProgressColumn(min_value=0.0, max_value=1.0)
                for member in members
            },
        )


def _guests(user: User) -> list[User]:
    """People added for this session.

    Their keys are checked once and only their ids are kept, so a guest's key does not stay in
    someone else's browser session.
    """
    library = state.get_application().library
    ids: list[int] = st.session_state.setdefault("guests", [])
    known = {member.user_id: member for member in library.users.all()}
    ids[:] = [guest for guest in ids if guest in known and guest != user.user_id]

    with st.form("add-guest", clear_on_submit=True):
        key = st.text_input("Sign-in key of another person", type="password")
        if st.form_submit_button("Add", disabled=len(ids) >= MAX_GUESTS):
            guest = library.tokens.authenticate(key.strip())
            if guest is None:
                st.error("That key is not valid or has expired.")
            elif guest == user.user_id or guest in ids:
                st.warning("They are already in the group.")
            else:
                ids.append(guest)

    for guest in list(ids):
        name, action = st.columns([4, 1])
        name.write(known[guest].name)
        action.button("Remove", key=f"guest-{guest}", on_click=ids.remove, args=(guest,))
    return [known[guest] for guest in ids]
