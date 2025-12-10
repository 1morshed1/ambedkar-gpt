"""
Answer validation utilities for the RAG system.
Ensures answers are grounded in the provided context and detects hallucinations.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from statistics import mean
import numpy as np

from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of answer validation."""
    is_valid: bool
    confidence_score: float  # 0.0 to 1.0
    issues: List[str]
    missing_entities: List[str]
    hallucination_score: float  # 0.0 to 1.0 (lower is better)
    
    def __str__(self) -> str:
        status = "✓ VALID" if self.is_valid else "✗ INVALID"
        return f"{status} | Confidence: {self.confidence_score:.2%} | Hallucination: {self.hallucination_score:.2%}"


class AnswerValidator:
    """
    Validates answers from the RAG system to ensure they are:
    1. Grounded in the provided context
    2. Not hallucinating information
    3. Relevant to the question
    """
    
    def __init__(self, similarity_threshold: float = 0.7):
        """
        Args:
            similarity_threshold: Minimum similarity score for context relevance
        """
        self.similarity_threshold = similarity_threshold
        self.stop_words = {
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been'
        }
    
    def extract_key_entities(self, text: str) -> List[str]:
        """
        Extract key entities (nouns, proper nouns) from text.
        Simple implementation - in production, use NER.
        """
        # Remove punctuation and convert to lowercase
        text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
        
        # Split into words and filter
        words = text_clean.split()
        
        # Filter out stop words and short words
        entities = [
            word for word in words 
            if word not in self.stop_words and len(word) > 2
        ]
        
        # Remove duplicates but preserve order
        seen = set()
        unique_entities = []
        for entity in entities:
            if entity not in seen:
                seen.add(entity)
                unique_entities.append(entity)
        
        return unique_entities
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate simple Jaccard similarity between two texts.
        For better accuracy, use sentence transformers.
        """
        # Extract entities
        entities1 = set(self.extract_key_entities(text1))
        entities2 = set(self.extract_key_entities(text2))
        
        if not entities1 and not entities2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(entities1.intersection(entities2))
        union = len(entities1.union(entities2))
        
        return intersection / union if union > 0 else 0.0
    
    def validate_answer_in_context(
        self, 
        answer: str, 
        context_chunks: List[str],
        question: Optional[str] = None
    ) -> ValidationResult:
        """
        Validate that an answer is grounded in the provided context chunks.
        
        Args:
            answer: The generated answer to validate
            context_chunks: List of context chunks used for generation
            question: Original question (optional, for relevance checking)
        
        Returns:
            ValidationResult object
        """
        issues = []
        missing_entities = []
        
        # Combine all context chunks
        full_context = " ".join(context_chunks)
        
        # 1. Check if answer claims no knowledge
        if self._is_no_knowledge_answer(answer):
            return ValidationResult(
                is_valid=True,
                confidence_score=1.0,
                issues=["Answer correctly indicates no knowledge"],
                missing_entities=[],
                hallucination_score=0.0
            )
        
        # 2. Extract entities from answer
        answer_entities = self.extract_key_entities(answer)
        
        # 3. Check each entity against context
        for entity in answer_entities:
            # Simple substring check (can be improved)
            if entity.lower() not in full_context.lower():
                missing_entities.append(entity)
        
        # 4. Calculate similarity scores
        chunk_similarities = []
        for chunk in context_chunks:
            similarity = self.calculate_similarity(answer, chunk)
            chunk_similarities.append(similarity)
        
        avg_similarity = mean(chunk_similarities) if chunk_similarities else 0.0
        
        # 5. Check for hallucination indicators
        hallucination_score = self._calculate_hallucination_score(answer, full_context)
        
        # 6. Check relevance to question if provided
        relevance_score = 1.0
        if question:
            relevance_score = self.calculate_similarity(answer, question)
            if relevance_score < 0.3:
                issues.append(f"Low relevance to question: {relevance_score:.2%}")
        
        # 7. Compile issues
        if missing_entities:
            issues.append(f"Entities not found in context: {missing_entities[:3]}")
        
        if avg_similarity < self.similarity_threshold:
            issues.append(f"Low context similarity: {avg_similarity:.2%}")
        
        if hallucination_score > 0.5:
            issues.append(f"Possible hallucination detected: {hallucination_score:.2%}")
        
        # 8. Calculate overall confidence
        confidence_score = self._calculate_confidence_score(
            avg_similarity, 
            relevance_score, 
            hallucination_score,
            len(missing_entities)
        )
        
        # 9. Determine if answer is valid
        is_valid = (
            confidence_score >= 0.6 and 
            hallucination_score < 0.7 and
            not (len(missing_entities) > 3 and avg_similarity < 0.3)
        )
        
        return ValidationResult(
            is_valid=is_valid,
            confidence_score=confidence_score,
            issues=issues,
            missing_entities=missing_entities[:5],  # Limit output
            hallucination_score=hallucination_score
        )
    
    def _is_no_knowledge_answer(self, answer: str) -> bool:
        """Check if answer indicates lack of knowledge."""
        no_knowledge_phrases = [
            "cannot answer",
            "don't know",
            "do not know",
            "not in the context",
            "not provided in",
            "not mentioned in",
            "no information",
            "based on the provided context",
            "context doesn't contain"
        ]
        
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in no_knowledge_phrases)
    
    def _calculate_hallucination_score(self, answer: str, context: str) -> float:
        """
        Calculate hallucination score based on various heuristics.
        Lower score = less hallucination.
        """
        scores = []
        
        # 1. Check for specific claims with numbers/dates
        numbers_in_answer = re.findall(r'\b\d{4}\b|\b\d+\.\d+\b', answer)
        if numbers_in_answer:
            numbers_in_context = re.findall(r'\b\d{4}\b|\b\d+\.\d+\b', context)
            missing_numbers = [n for n in numbers_in_answer if n not in numbers_in_context]
            if missing_numbers:
                scores.append(0.8)  # High hallucination risk
        
        # 2. Check for named entities (simple version)
        # Capitalized words that might be proper nouns
        potential_proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', answer)
        if len(potential_proper_nouns) > 2:
            # Check if they appear in context
            missing_pn = [pn for pn in potential_proper_nouns if pn not in context]
            if missing_pn:
                scores.append(0.6)
        
        # 3. Check for definitive statements without context support
        definitive_phrases = [
            "definitely", "certainly", "absolutely", 
            "always", "never", "every", "all", "none"
        ]
        definitive_count = sum(1 for phrase in definitive_phrases if phrase in answer.lower())
        if definitive_count > 1:
            scores.append(0.4)
        
        # 4. Check answer length vs content ratio
        if len(answer.split()) > 100 and len(context.split()) < 50:
            scores.append(0.7)
        
        return mean(scores) if scores else 0.0
    
    def _calculate_confidence_score(
        self, 
        context_similarity: float,
        relevance_score: float,
        hallucination_score: float,
        missing_entities_count: int
    ) -> float:
        """Calculate overall confidence score from multiple factors."""
        # Weight the factors
        weights = {
            'context_similarity': 0.4,
            'relevance': 0.3,
            'hallucination': 0.2,
            'missing_entities': 0.1
        }
        
        # Normalize missing entities (more missing = lower score)
        entities_score = max(0, 1 - (missing_entities_count * 0.1))
        
        # Calculate weighted score
        confidence = (
            weights['context_similarity'] * context_similarity +
            weights['relevance'] * relevance_score +
            weights['hallucination'] * (1 - hallucination_score) +
            weights['missing_entities'] * entities_score
        )
        
        return min(max(confidence, 0.0), 1.0)
    
    def validate_source_relevance(
        self, 
        question: str, 
        source_chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Validate the relevance of retrieved source chunks to the question.
        
        Args:
            question: The original question
            source_chunks: List of source chunks with metadata
        
        Returns:
            Filtered and scored source chunks
        """
        validated_chunks = []
        
        for chunk in source_chunks:
            chunk_text = chunk.get('content', '') or chunk.get('page_content', '')
            
            # Calculate similarity
            similarity = self.calculate_similarity(question, chunk_text)
            
            # Check if above threshold
            is_relevant = similarity >= self.similarity_threshold
            
            validated_chunk = {
                **chunk,
                'relevance_score': similarity,
                'is_relevant': is_relevant
            }
            
            validated_chunks.append(validated_chunk)
            
            logger.debug(
                f"Chunk relevance: {similarity:.2%} | "
                f"Relevant: {is_relevant} | "
                f"Length: {len(chunk_text)} chars"
            )
        
        # Sort by relevance score
        validated_chunks.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return validated_chunks


# Helper function for easy validation
def validate_rag_response(
    question: str,
    answer: str,
    source_chunks: List[str],
    validator: Optional[AnswerValidator] = None
) -> Tuple[bool, ValidationResult, Dict[str, Any]]:
    """
    Convenience function to validate a RAG response.
    
    Returns:
        Tuple of (is_valid, validation_result, metadata)
    """
    if validator is None:
        validator = AnswerValidator()
    
    # Validate answer
    validation_result = validator.validate_answer_in_context(
        answer=answer,
        context_chunks=source_chunks,
        question=question
    )
    
    # Validate source relevance
    source_dicts = [{'content': chunk} for chunk in source_chunks]
    validated_sources = validator.validate_source_relevance(question, source_dicts)
    
    # Compile metadata
    metadata = {
        'source_relevance_scores': [s['relevance_score'] for s in validated_sources],
        'avg_source_relevance': mean([s['relevance_score'] for s in validated_sources]) if validated_sources else 0.0,
        'relevant_sources_count': sum(1 for s in validated_sources if s['is_relevant']),
        'total_sources': len(validated_sources)
    }
    
    return validation_result.is_valid, validation_result, metadata


if __name__ == "__main__":
    # Test the validator
    validator = AnswerValidator()
    
    # Test case 1: Good answer
    context = ["Dr. B.R. Ambedkar was a prominent Indian jurist, economist, and social reformer."]
    answer = "Dr. B.R. Ambedkar was an Indian jurist and social reformer."
    question = "Who was B.R. Ambedkar?"
    
    is_valid, result, metadata = validate_rag_response(question, answer, context, validator)
    print("Test 1 - Good answer:")
    print(f"Answer: {answer}")
    print(f"Validation: {result}")
    print(f"Metadata: {metadata}")
    print()
    
    # Test case 2: Hallucinated answer
    context = ["Dr. B.R. Ambedkar was born in 1891."]
    answer = "Dr. B.R. Ambedkar was born in 1900 and was the first president of India."
    question = "When was Ambedkar born?"
    
    is_valid, result, metadata = validate_rag_response(question, answer, context, validator)
    print("Test 2 - Hallucinated answer:")
    print(f"Answer: {answer}")
    print(f"Validation: {result}")
    print(f"Issues: {result.issues}")
    print()
    
    # Test case 3: No knowledge answer
    context = ["The speech discusses constitutional morality."]
    answer = "I cannot answer this question based on the provided context."
    question = "What is Ambedkar's favorite color?"
    
    is_valid, result, metadata = validate_rag_response(question, answer, context, validator)
    print("Test 3 - No knowledge answer:")
    print(f"Answer: {answer}")
    print(f"Validation: {result}")