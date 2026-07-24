"""Contrastive persona-vector extraction and inference-time steering."""

from persona_vectors.artifact import PersonaVectorArtifact
from persona_vectors.pipeline import train_persona_vector
from persona_vectors.steering import SteeringContext

__all__ = ["PersonaVectorArtifact", "SteeringContext", "train_persona_vector"]
__version__ = "0.1.0"

