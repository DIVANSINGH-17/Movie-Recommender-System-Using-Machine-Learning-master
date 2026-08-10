"""Application layer shared by the command line, the HTTP API and the web interface."""

from movie_recommender.service.recommendation import Mode, RecommendationService, Request

__all__ = ["Mode", "RecommendationService", "Request"]
