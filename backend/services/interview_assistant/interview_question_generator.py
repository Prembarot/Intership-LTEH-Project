"""Compatibility facade exporting separated Common JD & Candidate Question services."""

from services.interview_assistant.candidate_question_service import (
    CandidateQuestionService,
    candidate_question_service,
)
from services.interview_assistant.common_jd_question_service import (
    CommonJDQuestionService,
    common_jd_question_service,
)

InterviewQuestionGeneratorService = CandidateQuestionService
interview_question_service = candidate_question_service

__all__ = [
    "CandidateQuestionService",
    "CommonJDQuestionService",
    "InterviewQuestionGeneratorService",
    "candidate_question_service",
    "common_jd_question_service",
    "interview_question_service",
]
