"""Grounding verification (spec §6.8, D35, D37): does this evidence support this claim?

``service.GroundingVerifier`` asks the ``verifier`` role about one claim, showing it only the
evidence chunks it is given. Shared by every pipeline that verifies (pipelines never import
each other). Above ``retrieval``, below ``jobs`` (plan B24).
"""
