"""Response schemas for LLM anomaly detection using Pydantic"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from pydantic import BaseModel, Field, validator, model_validator, ConfigDict
from typing import Dict, List, Optional, Any, Union
from datetime import datetime

class ParsingResult(BaseModel):
    """Result of response parsing attempt with detailed metadata"""
    success: bool = Field(..., description="Whether parsing was successful")
    predictions: Optional[List[int]] = Field(None, description="Predictions if successful")
    explanations: Optional[List[Any]] = Field(None, description="Explanations if available")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    key_used: Optional[str] = Field(None, description="JSON key used for predictions")
    raw_response: Optional[str] = Field(None, description="Raw response from LLM (full unsliced content)")
    raw_json: Optional[Union[Dict[str, Any], List[Any]]] = Field(None, description="Raw JSON if available (dict or list)")
    strategy_used: Optional[str] = Field(None, description="Extraction strategy that worked")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence in the parsing result")
    error_feedback: Optional[str] = Field(None, description="Error feedback for retry attempts")

class AnomalyPrediction(BaseModel):
    """Individual building anomaly prediction"""
    building_id: int = Field(..., description="Building identifier")
    status: List[int] = Field(..., description="List of 0/1 predictions for each timestep")
    timestamps: Optional[List[datetime]] = Field(None, description="Timestamps for each prediction")
    
    @validator('status')
    def validate_status_values(cls, v):
        if not all(x in [0, 1] for x in v):
            raise ValueError('Status values must be 0 or 1 only')
        if len(v) == 0:
            raise ValueError('Status list cannot be empty')
        return v

class LLMResponseMetadata(BaseModel):
    """Metadata about LLM response"""
    model_config = ConfigDict(protected_namespaces=())  # Allow model_ prefixed fields
    
    model_name: str = Field(..., description="Name of the model used")
    model_type: str = Field(..., description="Type of model (api/ollama)")
    prompt_tokens: int = Field(0, ge=0, description="Number of tokens in prompt")
    completion_tokens: int = Field(0, ge=0, description="Number of tokens in completion")
    total_tokens: int = Field(0, ge=0, description="Total tokens used")
    inference_time: float = Field(0.0, ge=0.0, description="Time taken for inference in seconds")
    generation_time: float = Field(0.0, ge=0.0, description="Time taken for generation in seconds")
    cost: float = Field(0.0, ge=0.0, description="Cost of the API call")
    success: bool = Field(False, description="Whether the response was successful")
    error_type: Optional[str] = Field(None, description="Type of error if failed")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    raw_response: str = Field("", description="Raw response from LLM")
    knowledge_level: int = Field(0, ge=0, le=4, description="Knowledge injection level used")
    window_size: int = Field(0, ge=0, description="Window size used")
    experiment_id: str = Field("", description="Experiment identifier")
    timestamp: datetime = Field(default_factory=datetime.now, description="Timestamp of response")
    retry_count: int = Field(0, ge=0, description="Number of retry attempts")
    final_temperature: float = Field(0.0, ge=0.0, le=1.0, description="Final temperature used")
    dynamic_max_tokens_used: Optional[int] = Field(None, description="Max tokens dynamically calculated")

class AnomalyDetectionResponse(BaseModel):
    """Complete anomaly detection response"""
    predictions: Dict[int, AnomalyPrediction] = Field(..., description="Predictions by building ID")
    metadata: LLMResponseMetadata = Field(..., description="Response metadata")
    
    @model_validator(mode='after')
    def validate_predictions_match_metadata(self) -> 'AnomalyDetectionResponse':
        predictions = self.predictions
        metadata = self.metadata
        if predictions and metadata:
            window_size = metadata.window_size
            for building_id, pred in predictions.items():
                if len(pred.status) != window_size:
                    # Adjust predictions to match metadata window size
                    if len(pred.status) < window_size:
                        pred.status.extend([0] * (window_size - len(pred.status)))
                    else:
                        pred.status = pred.status[:window_size]
        return self

class ExperimentResult(BaseModel):
    """Experiment result schema"""
    config: Dict[str, Any] = Field(..., description="Experiment configuration")
    ground_truth: List[int] = Field(..., description="Ground truth labels")
    predictions: List[int] = Field(..., description="Predicted labels")
    timestamps: List[datetime] = Field(..., description="Timestamps for each prediction")
    response: AnomalyDetectionResponse = Field(..., description="Complete LLM response")
    metrics: Dict[str, float] = Field(default_factory=dict, description="Evaluation metrics")
    timestamp: datetime = Field(default_factory=datetime.now, description="Timestamp of result")

class PromptResponse(BaseModel):
    """Schema for validated prompt responses"""
    building_id: int
    status: List[int]
    raw_response: str
    
    @validator('status')
    def validate_status_length(cls, v, values, **kwargs):
        # Validation will be done after parsing
        return v


def anomaly_indices_schema(expected_length: int, explanations: bool) -> dict:
    """Return the JSON schema of a sparse answer, so that Ollama allows only existing hours and valid JSON."""
    index = {"type": "integer", "minimum": 0, "maximum": expected_length - 1}
    properties = {"anomaly_indices": {"type": "array", "items": index, "maxItems": expected_length}}
    if explanations:
        properties["explanations"] = {"type": "array", "maxItems": expected_length, "items": {
            "type": "object", "properties": {"index": index, "reason": {"type": "string"}}, "required": ["index", "reason"]}}
    return {"type": "object", "properties": properties, "required": list(properties)}
