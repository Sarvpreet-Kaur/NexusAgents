from __future__ import annotations
import base64
import io
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, Tuple
import asyncio
import json
import sys
import argparse
import os
from pathlib import Path
import signal
import async_timeout

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - [%(process)d] - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("document_agent.log")  # Production logging to file
    ]
)
logger = logging.getLogger(__name__)


class ContentType(Enum):
    UNKNOWN = "unknown"
    TEXT_DOCUMENT = "text_document"
    PRINTED_IMAGE = "printed_image"
    HANDWRITTEN_DOCUMENT = "handwritten_document"
    SCREENSHOT = "screenshot"
    DIAGRAM = "diagram"


class ProcessingStatus(Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    ERROR = "error"
    VALIDATION_FAILED = "validation_failed"


class ErrorCode(Enum):
    INVALID_INPUT = "invalid_input"
    IMAGE_TOO_LARGE = "image_too_large"
    OCR_FAILED = "ocr_failed"
    DEPENDENCY_ERROR = "dependency_error"
    TIMEOUT = "timeout"
    MEMORY_STORAGE_FAILED = "memory_storage_failed"


@dataclass(frozen=True)
class ImageData:
    data: bytes
    file_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    filename: str = "image.jpg"
    content_type: str = "image/jpeg"
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    
    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise ValueError("Image data must be bytes")
        if len(self.data) == 0:
            raise ValueError("Image data cannot be empty")
        if len(self.data) > 50 * 1024 * 1024:
            raise ValueError("Image data too large")
    
    @classmethod
    def from_base64(cls, base64_string: str, filename: str = "image.jpg") -> ImageData:
        try:
            if base64_string.startswith("data:image/"):
                base64_string = base64_string.split(",", 1)[1]
            
            image_bytes = base64.b64decode(base64_string, validate=True)
            return cls(image_bytes, filename=filename, metadata={"source": "base64"})
        
        except (ValueError, base64.binascii.Error) as e:
            logger.error(f"Invalid base64 data: {e}")
            raise ValueError(f"Invalid base64 image data: {e}") from e
    
    def to_base64(self) -> str:
        return base64.b64encode(self.data).decode("utf-8")
    
    def get_size(self) -> int:
        return len(self.data)


@dataclass
class ProcessingResult:
    status: ProcessingStatus
    content_type: ContentType
    extracted_text: str = ""
    confidence: float = 0.0
    word_count: int = 0
    processing_time: float = 0.0
    error_code: Optional[ErrorCode] = None
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    memory_ids: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "content_type": self.content_type.value,
            "extracted_text": self.extracted_text,
            "confidence": round(self.confidence, 3),
            "word_count": self.word_count,
            "processing_time": round(self.processing_time, 3),
            "error_code": self.error_code.value if self.error_code else None,
            "error_message": self.error_message,
            "metadata": self.metadata,
            "memory_ids": self.memory_ids,
        }


class VectorDB(Protocol):
    async def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]: ...
    async def similarity_search(self, query: str, k: int = 3) -> List[Dict[str, Any]]: ...
    async def get_collection_stats(self) -> Dict[str, Any]: ...


class RAGModel(Protocol):
    async def generate(self, prompt: str, context: List[Dict[str, Any]] = None) -> str: ...


class OCREngine(ABC):
    def __init__(self) -> None:
        self.engine_name = "base"
        self.supported_content_types = [ContentType.PRINTED_IMAGE]
    
    @abstractmethod
    async def extract_text(self, image_data: ImageData, content_type: ContentType) -> Dict[str, Any]: ...
    
    def supports_content_type(self, content_type: ContentType) -> bool:
        return content_type in self.supported_content_types


class TesseractOCR(OCREngine):
    def __init__(self) -> None:
        super().__init__()
        self.engine_name = "tesseract"
        self.supported_content_types = [
            ContentType.PRINTED_IMAGE,
            ContentType.HANDWRITTEN_DOCUMENT,
            ContentType.SCREENSHOT,
            ContentType.DIAGRAM
        ]
        self._initialize_engine()
    
    def _initialize_engine(self) -> None:
        try:
            import pytesseract
            from PIL import Image, ImageEnhance, ImageFilter
            self.pytesseract = pytesseract
            self.Image = Image
            self.ImageEnhance = ImageEnhance
            self.ImageFilter = ImageFilter
        except ImportError as e:
            logger.error(f"Tesseract dependencies not available: {e}")
            raise
    
    async def extract_text(self, image_data: ImageData, content_type: ContentType) -> Dict[str, Any]:
        try:
            start_time = time.time()
            img = self.Image.open(io.BytesIO(image_data.data))
            img = await self._preprocess_image(img, content_type)
            config = self._get_config(content_type)
            text = self.pytesseract.image_to_string(img, config=config).strip()
            processing_time = time.time() - start_time
            
            return {
                "success": True,
                "text": text,
                "engine": self.engine_name,
                "confidence": self._estimate_confidence(text),
                "word_count": len(text.split()),
                "processing_time": processing_time,
            }
            
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "engine": self.engine_name,
            }
    
    async def _preprocess_image(self, img: Any, content_type: ContentType) -> Any:
        if img.mode != "L":
            img = img.convert("L")
        
        if content_type == ContentType.HANDWRITTEN_DOCUMENT:
            img = img.filter(self.ImageFilter.MedianFilter(size=3))
            enhancer = self.ImageEnhance.Sharpness(img)
            img = enhancer.enhance(2.0)
        else:
            enhancer = self.ImageEnhance.Contrast(img)
            img = enhancer.enhance(2.0)
        
        return img
    
    def _get_config(self, content_type: ContentType) -> str:
        base_config = "--oem 3 --dpi 300"
        if content_type == ContentType.HANDWRITTEN_DOCUMENT:
            return f"{base_config} --psm 8"
        elif content_type == ContentType.SCREENSHOT:
            return f"{base_config} --psm 6"
        else:
            return f"{base_config} --psm 6"
    
    def _estimate_confidence(self, text: str) -> float:
        if not text.strip():
            return 0.0
        
        words = text.split()
        if len(words) < 2:
            return 0.3
        
        word_chars_ratio = sum(len(re.findall(r"[a-zA-Z0-9]", word)) for word in words) / sum(len(word) for word in words)
        
        if len(words) > 10 and word_chars_ratio > 0.7:
            return 0.9
        elif len(words) > 5 and word_chars_ratio > 0.5:
            return 0.7
        else:
            return 0.5


class ContentClassifier:
    def __init__(self) -> None:
        self._dependencies_available = self._check_dependencies()
    
    def _check_dependencies(self) -> bool:
        try:
            from PIL import Image
            import pytesseract
            return True
        except ImportError:
            logger.warning("Content classification dependencies not available")
            return False
    
    async def classify_content(self, image_data: ImageData) -> ContentType:
        if not self._dependencies_available:
            return await self._basic_classification(image_data)
        
        try:
            from PIL import Image
            import pytesseract
            
            img = Image.open(io.BytesIO(image_data.data))
            sample_text = pytesseract.image_to_string(img, config="--psm 6 --oem 3").lower()
            
            if await self._is_handwritten_like(sample_text):
                return ContentType.HANDWRITTEN_DOCUMENT
            elif await self._is_screenshot_like(sample_text, img.size):
                return ContentType.SCREENSHOT
            elif await self._is_diagram_like(sample_text):
                return ContentType.DIAGRAM
            elif len(sample_text.strip()) > 5:
                return ContentType.PRINTED_IMAGE
            else:
                return ContentType.UNKNOWN
                
        except Exception as e:
            logger.warning(f"Advanced classification failed: {e}, using basic classification")
            return await self._basic_classification(image_data)
    
    async def _basic_classification(self, image_data: ImageData) -> ContentType:
        filename = image_data.filename.lower()
        
        screenshot_indicators = ["screenshot", "screen", "capture", "snip"]
        if any(indicator in filename for indicator in screenshot_indicators):
            return ContentType.SCREENSHOT
        
        diagram_indicators = ["diagram", "chart", "graph", "flowchart"]
        if any(indicator in filename for indicator in diagram_indicators):
            return ContentType.DIAGRAM
        
        handwritten_indicators = ["handwritten", "note", "memo", "letter"]
        if any(indicator in filename for indicator in handwritten_indicators):
            return ContentType.HANDWRITTEN_DOCUMENT
        
        return ContentType.PRINTED_IMAGE
    
    async def _is_handwritten_like(self, text: str) -> bool:
        if not text.strip():
            return False
        
        lines = text.split("\n")
        if len(lines) < 2:
            return False
        
        irregular_caps = sum(1 for line in lines if not line.islower() and not line.isupper()) > len(lines) * 0.5
        short_lines = sum(1 for line in lines if len(line.split()) < 4) > len(lines) * 0.6
        has_handwriting_terms = any(term in text for term in ["note", "memo", "dear", "sincerely"])
        
        return irregular_caps or short_lines or has_handwriting_terms
    
    async def _is_screenshot_like(self, text: str, image_size: Tuple[int, int]) -> bool:
        common_ui_terms = ["file", "edit", "view", "help", "menu", "button", "click", "window", "application"]
        has_ui_terms = any(term in text for term in common_ui_terms)
        
        common_resolutions = [(1920, 1080), (1366, 768), (1536, 864), (1280, 720)]
        is_common_resolution = image_size in common_resolutions
        
        return has_ui_terms or is_common_resolution
    
    async def _is_diagram_like(self, text: str) -> bool:
        diagram_terms = ["diagram", "chart", "graph", "flow", "process", "arrow", "node", "edge", "connection"]
        has_diagram_terms = any(term in text for term in diagram_terms)
        
        words = text.split()
        avg_word_length = sum(len(word) for word in words) / len(words) if words else 0
        
        return has_diagram_terms or (len(words) < 8 and avg_word_length < 6)


class DocumentImageAgent:
    def __init__(
        self,
        vector_db: VectorDB,
        rag_model: RAGModel,
        agent_name: str = "document_image_rag_agent",
        max_image_size: int = 10 * 1024 * 1024,
        ocr_timeout: int = 30,
        enable_metrics: bool = True,
        max_workers: int = None,
    ) -> None:
        self.vector_db = vector_db
        self.rag_model = rag_model
        self.agent_name = agent_name
        self.max_image_size = max_image_size
        self.ocr_timeout = ocr_timeout
        self.enable_metrics = enable_metrics
        
        self.classifier = ContentClassifier()
        self.ocr_engines: Dict[str, OCREngine] = {}
        self._initialize_ocr_engines()
        
        # Configure thread pool with reasonable limits
        max_workers = max_workers or min(32, (os.cpu_count() or 1) + 4)
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="doc_agent")
        
        self.activation_keywords = [
            "document", "file", "pdf", "text", "content", "write", "note", "memo", "paper",
            "image", "picture", "photo", "screenshot", "scan", "diagram", "chart", "graph",
            "read this", "process this", "analyze this", "extract text", "what does this say",
            "handwritten", "handwriting", "written note", "scanned document",
        ]
        
        # Statistics for monitoring
        self._processing_stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_processing_time": 0.0,
        }
        
        logger.info(f"DocumentImageAgent initialized: {agent_name} (max_workers: {max_workers})")
    
    def _initialize_ocr_engines(self) -> None:
        try:
            self.ocr_engines["tesseract"] = TesseractOCR()
            logger.info("Tesseract OCR engine initialized")
        except ImportError:
            logger.warning("Tesseract OCR not available")
    
    async def should_activate(self, query: str, context: Dict[str, Any]) -> Tuple[bool, float]:
        query_lower = query.lower()
        
        direct_terms = [self.agent_name, "document agent", "image agent", "ocr agent"]
        if any(term in query_lower for term in direct_terms):
            return True, 1.0
        
        has_image_data = any(key in context for key in ["image_data", "base64_image", "image_bytes", "pil_image"])
        if has_image_data:
            return True, 0.9
        
        keyword_matches = sum(1 for keyword in self.activation_keywords if keyword in query_lower)
        keyword_confidence = min(1.0, keyword_matches / 3)
        should_activate = keyword_confidence >= 0.7
        
        logger.debug(f"Activation check - query: {query[:50]}, keywords: {keyword_matches}, confidence: {keyword_confidence:.2f}")
        
        return should_activate, keyword_confidence
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        request_id = str(uuid.uuid4())[:8]
        
        self._processing_stats["total_requests"] += 1
        logger.info(f"Processing request {request_id}")
        
        try:
            # Validate input
            if not await self._validate_input(input_data):
                return await self._create_error_response(
                    "Invalid input data provided",
                    ErrorCode.INVALID_INPUT,
                    request_id,
                    start_time
                )
            
            image_data = await self._extract_image_data(input_data, request_id)
            if not image_data:
                return await self._create_error_response(
                    "No valid image data provided",
                    ErrorCode.INVALID_INPUT,
                    request_id,
                    start_time
                )
            
            if not await self._validate_image_size(image_data, request_id):
                return await self._create_error_response(
                    f"Image size {image_data.get_size()} exceeds maximum {self.max_image_size}",
                    ErrorCode.IMAGE_TOO_LARGE,
                    request_id,
                    start_time
                )
            
            content_type = await self.classifier.classify_content(image_data)
            logger.info(f"Request {request_id}: Classified as {content_type.value}")
            
            extraction_result = await self._extract_text_with_ocr(image_data, content_type, request_id)
            memory_ids = await self._store_in_rag_memory(extraction_result, image_data, input_data, request_id)
            response = await self._generate_response(extraction_result, input_data, memory_ids, request_id, start_time)
            
            # Update statistics
            if extraction_result.status == ProcessingStatus.SUCCESS:
                self._processing_stats["successful_requests"] += 1
            else:
                self._processing_stats["failed_requests"] += 1
            
            processing_time = time.time() - start_time
            self._processing_stats["total_processing_time"] += processing_time
            
            logger.info(f"Request {request_id}: Processing completed successfully in {processing_time:.2f}s")
            return response
            
        except asyncio.TimeoutError:
            logger.error(f"Request {request_id}: Processing timeout")
            return await self._create_error_response(
                "Processing timeout",
                ErrorCode.TIMEOUT,
                request_id,
                start_time
            )
        except Exception as e:
            self._processing_stats["failed_requests"] += 1
            logger.error(f"Request {request_id}: Processing failed - {str(e)}", exc_info=True)
            return await self._create_error_response(
                str(e),
                ErrorCode.OCR_FAILED,
                request_id,
                start_time
            )
    
    async def _validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data structure and types"""
        if not isinstance(input_data, dict):
            return False
        
        # Check for at least one image data source
        image_sources = ["image_data", "base64_image", "image_bytes", "pil_image", "image_path"]
        if not any(source in input_data for source in image_sources):
            logger.warning("No image data source found in input")
            return False
        
        return True
    
    async def _extract_image_data(self, input_data: Dict[str, Any], request_id: str) -> Optional[ImageData]:
        try:
            loop = asyncio.get_event_loop()
            
            if "image_data" in input_data and isinstance(input_data["image_data"], ImageData):
                return input_data["image_data"]
            
            elif "base64_image" in input_data:
                filename = input_data.get("filename", "image.jpg")
                return await loop.run_in_executor(
                    self.thread_pool,
                    lambda: ImageData.from_base64(input_data["base64_image"], filename)
                )
            
            elif "image_bytes" in input_data:
                image_bytes = input_data["image_bytes"]
                filename = input_data.get("filename", "image.jpg")
                content_type = input_data.get("content_type", "image/jpeg")
                return ImageData(image_bytes, filename=filename, content_type=content_type)
            
            elif "pil_image" in input_data:
                return await self._convert_pil_image(input_data["pil_image"])
            
            elif "image_path" in input_data:
                return await self._load_image_from_path(input_data["image_path"])
            
            else:
                logger.warning(f"Request {request_id}: No image data found")
                return None
            
        except Exception as e:
            logger.error(f"Request {request_id}: Image data extraction failed - {e}")
            return None
    
    async def _load_image_from_path(self, image_path: str) -> ImageData:
        """Load image from file path with validation"""
        try:
            # Validate file exists and is readable
            path = Path(image_path)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            if not path.is_file():
                raise ValueError(f"Path is not a file: {image_path}")
            
            def load_image():
                with open(image_path, 'rb') as f:
                    return f.read()
            
            loop = asyncio.get_event_loop()
            image_bytes = await loop.run_in_executor(self.thread_pool, load_image)
            filename = os.path.basename(image_path)
            
            # Validate it's a supported image format
            await self._validate_image_format(image_bytes, filename)
            
            return ImageData(image_bytes, filename=filename)
            
        except Exception as e:
            logger.error(f"Failed to load image from path {image_path}: {e}")
            raise
    
    async def _validate_image_format(self, image_bytes: bytes, filename: str) -> None:
        """Validate that the image is in a supported format"""
        try:
            from PIL import Image
            import io
            
            # Try to open with PIL to validate format
            img = Image.open(io.BytesIO(image_bytes))
            img.verify()  # Verify it's a valid image
            
            supported_formats = ['JPEG', 'PNG', 'BMP', 'GIF', 'TIFF', 'WEBP']
            if img.format not in supported_formats:
                logger.warning(f"Unsupported image format: {img.format} for file {filename}")
            
        except ImportError:
            # If PIL is not available, skip format validation
            pass
        except Exception as e:
            logger.warning(f"Image format validation failed for {filename}: {e}")
    
    async def _convert_pil_image(self, pil_image: Any) -> ImageData:
        try:
            from PIL import Image
            
            if not isinstance(pil_image, Image.Image):
                raise ValueError("pil_image must be a PIL Image object")
            
            def convert():
                buffer = io.BytesIO()
                pil_image.save(buffer, format="PNG")
                return buffer.getvalue()
            
            loop = asyncio.get_event_loop()
            image_bytes = await loop.run_in_executor(self.thread_pool, convert)
            
            return ImageData(image_bytes, filename="converted_image.png", content_type="image/png")
            
        except ImportError:
            raise ValueError("PIL (Pillow) is required for PIL image support")
    
    async def _validate_image_size(self, image_data: ImageData, request_id: str) -> bool:
        size = image_data.get_size()
        if size > self.max_image_size:
            logger.warning(f"Request {request_id}: Image too large - {size} > {self.max_image_size}")
            return False
        return True
    
    async def _extract_text_with_ocr(self, image_data: ImageData, content_type: ContentType, request_id: str) -> ProcessingResult:
        start_time = time.time()
        
        if not self.ocr_engines:
            return ProcessingResult(
                status=ProcessingStatus.ERROR,
                content_type=content_type,
                processing_time=time.time() - start_time,
                error_code=ErrorCode.DEPENDENCY_ERROR,
                error_message="No OCR engines available",
            )
        
        try:
            for engine_name, engine in self.ocr_engines.items():
                if not engine.supports_content_type(content_type):
                    continue
                
                try:
                    async with async_timeout.timeout(self.ocr_timeout):
                        ocr_result = await engine.extract_text(image_data, content_type)
                    
                    if ocr_result["success"]:
                        processing_time = time.time() - start_time
                        
                        logger.info(
                            f"Request {request_id}: OCR successful with {engine_name} - "
                            f"{ocr_result.get('word_count', 0)} words, "
                            f"confidence: {ocr_result.get('confidence', 0):.2f}"
                        )
                        
                        return ProcessingResult(
                            status=ProcessingStatus.SUCCESS,
                            content_type=content_type,
                            extracted_text=ocr_result["text"],
                            confidence=ocr_result.get("confidence", 0.5),
                            word_count=ocr_result.get("word_count", 0),
                            processing_time=processing_time,
                            metadata={
                                "ocr_engine": engine_name,
                                "content_type_detected": content_type.value,
                            },
                        )
                    
                except asyncio.TimeoutError:
                    logger.warning(f"Request {request_id}: OCR timeout with {engine_name}")
                    continue
                except Exception as e:
                    logger.warning(f"Request {request_id}: OCR failed with {engine_name} - {e}")
                    continue
            
            return ProcessingResult(
                status=ProcessingStatus.ERROR,
                content_type=content_type,
                processing_time=time.time() - start_time,
                error_code=ErrorCode.OCR_FAILED,
                error_message="All OCR engines failed to process the image",
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Request {request_id}: OCR processing exception - {e}")
            
            return ProcessingResult(
                status=ProcessingStatus.ERROR,
                content_type=content_type,
                processing_time=processing_time,
                error_code=ErrorCode.OCR_FAILED,
                error_message=f"OCR processing error: {str(e)}",
            )
    
    async def _store_in_rag_memory(self, result: ProcessingResult, image_data: ImageData, 
                                 input_data: Dict[str, Any], request_id: str) -> List[str]:
        store_in_memory = input_data.get("store_in_memory", True)
        
        if not store_in_memory or result.status != ProcessingStatus.SUCCESS:
            return []
        
        if not result.extracted_text.strip():
            return []
        
        try:
            document = {
                "content": result.extracted_text,
                "metadata": {
                    "agent": self.agent_name,
                    "request_id": request_id,
                    "content_type": result.content_type.value,
                    "source": f"image_processing_{image_data.filename}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "confidence": result.confidence,
                    "word_count": result.word_count,
                    "image_size": image_data.get_size(),
                    "filename": image_data.filename,
                    **result.metadata,
                },
            }
            
            memory_ids = await self.vector_db.add_documents([document])
            logger.info(f"Request {request_id}: Stored in RAG memory with IDs: {memory_ids}")
            
            return memory_ids
            
        except Exception as e:
            logger.error(f"Request {request_id}: Failed to store in RAG memory - {e}")
            return []
    
    async def _generate_response(self, result: ProcessingResult, input_data: Dict[str, Any],
                               memory_ids: List[str], request_id: str, start_time: float) -> Dict[str, Any]:
        total_time = time.time() - start_time
        
        response = result.to_dict()
        response.update({
            "agent": self.agent_name,
            "request_id": request_id,
            "total_processing_time": round(total_time, 3),
        })
        
        if memory_ids:
            response["memory_ids"] = memory_ids
        
        query = input_data.get("query", "")
        if query and result.status == ProcessingStatus.SUCCESS:
            try:
                async with async_timeout.timeout(10):  # Timeout for answer generation
                    answer = await self._generate_answer(query, result.extracted_text)
                response["answer"] = answer
            except asyncio.TimeoutError:
                logger.warning(f"Request {request_id}: Answer generation timeout")
                response["answer"] = "Answer generation timed out."
            except Exception as e:
                logger.warning(f"Request {request_id}: Answer generation failed - {e}")
                response["answer"] = "I processed the content but couldn't generate a specific answer."
        
        if result.content_type == ContentType.HANDWRITTEN_DOCUMENT:
            response["notes"] = "Handwritten content processed with specialized OCR"
            response["quality"] = "high" if result.confidence > 0.7 else "medium" if result.confidence > 0.4 else "low"
        
        return response
    
    async def _generate_answer(self, query: str, context_text: str) -> str:
        try:
            prompt = f"""Based on the following content, please answer the user's question accurately and concisely.

CONTENT:
{context_text}

QUESTION: {query}

Provide a direct answer based only on the content above. If the content doesn't contain relevant information, state that clearly.

ANSWER:"""
            
            context_doc = [{"content": context_text, "metadata": {"source": "current_processing"}}]
            answer = await self.rag_model.generate(prompt, context_doc)
            
            return answer.strip()
            
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return "I encountered an error while generating an answer based on the content."
    
    async def _create_error_response(self, error_message: str, error_code: ErrorCode, 
                                   request_id: str, start_time: float) -> Dict[str, Any]:
        return {
            "status": ProcessingStatus.ERROR.value,
            "agent": self.agent_name,
            "request_id": request_id,
            "error_message": error_message,
            "error_code": error_code.value,
            "total_processing_time": round(time.time() - start_time, 3),
        }
    
    async def health_check(self) -> Dict[str, Any]:
        health_status = {
            "status": "healthy",
            "agent": self.agent_name,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "components": {},
            "statistics": self._processing_stats.copy(),
        }
        
        # Calculate average processing time
        if self._processing_stats["total_requests"] > 0:
            avg_time = self._processing_stats["total_processing_time"] / self._processing_stats["total_requests"]
            health_status["statistics"]["average_processing_time"] = round(avg_time, 3)
        
        health_status["components"]["ocr_engines"] = {
            "available": list(self.ocr_engines.keys()),
            "status": "healthy" if self.ocr_engines else "degraded",
        }
        
        try:
            import pytesseract
            from PIL import Image
            health_status["components"]["dependencies"] = {
                "pytesseract": "available",
                "PIL": "available",
                "status": "healthy",
            }
        except ImportError as e:
            health_status["components"]["dependencies"] = {
                "status": "degraded",
                "missing": str(e),
            }
            health_status["status"] = "degraded"
        
        try:
            stats = await self.vector_db.get_collection_stats()
            health_status["components"]["vector_db"] = {
                "status": "healthy",
                "stats": stats,
            }
        except Exception as e:
            health_status["components"]["vector_db"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            health_status["status"] = "unhealthy"
        
        # Check thread pool health
        health_status["components"]["thread_pool"] = {
            "status": "healthy",
            "max_workers": self.thread_pool._max_workers,
            "active_threads": len([t for t in self.thread_pool._threads if t.is_alive()]),
        }
        
        return health_status
    
    async def get_capabilities(self) -> Dict[str, Any]:
        return {
            "name": self.agent_name,
            "type": "document_image_rag_agent",
            "description": "Production-ready RAG agent for document and image processing with OCR",
            "version": "1.0.0",
            "capabilities": [
                "content_type_classification",
                "handwritten_text_ocr",
                "printed_text_ocr",
                "screenshot_processing",
                "in_memory_processing",
                "base64_image_processing",
                "rag_memory_integration",
                "query_answering",
            ],
            "supported_input_formats": ["base64_image", "image_bytes", "ImageData", "pil_image", "image_path"],
            "max_image_size": self.max_image_size,
            "available_ocr_engines": list(self.ocr_engines.keys()),
            "activation_keywords": self.activation_keywords,
        }
    
    async def shutdown(self):
        """Clean shutdown of the agent"""
        logger.info("Shutting down DocumentImageAgent...")
        self.thread_pool.shutdown(wait=True)
        logger.info("DocumentImageAgent shutdown complete")


class MockVectorDB:
    async def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        await asyncio.sleep(0.1)  # Simulate database operation
        return [f"doc_{uuid.uuid4().hex[:8]}" for _ in documents]
    
    async def similarity_search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        return []
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        return {"total_documents": 0, "status": "healthy"}


class MockRAGModel:
    async def generate(self, prompt: str, context: List[Dict[str, Any]] = None) -> str:
        await asyncio.sleep(0.1)  # Simulate model inference
        return "This is a mock response based on the processed content."


async def create_document_image_agent(
    vector_db: VectorDB = None,
    rag_model: RAGModel = None,
    agent_name: str = "document_image_rag_agent",
    max_image_size: int = 10 * 1024 * 1024,
) -> DocumentImageAgent:
    """Factory function to create a DocumentImageAgent with default mocks if needed"""
    if vector_db is None:
        vector_db = MockVectorDB()
    if rag_model is None:
        rag_model = MockRAGModel()
    
    return DocumentImageAgent(
        vector_db=vector_db,
        rag_model=rag_model,
        agent_name=agent_name,
        max_image_size=max_image_size,
    )


class DocumentImageAgentServer:
    """Production-ready server for the Document Image Agent"""
    
    def __init__(self, agent: DocumentImageAgent, host: str = "0.0.0.0", port: int = 8000):
        self.agent = agent
        self.host = host
        self.port = port
        self._shutdown_event = asyncio.Event()
    
    async def handle_request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle incoming requests"""
        start_time = time.time()
        client_addr = writer.get_extra_info('peername')
        request_id = str(uuid.uuid4())[:8]
        
        logger.info(f"Request {request_id} from {client_addr}")
        
        try:
            # Read request
            data = await reader.read(1024 * 1024)  # 1MB max
            if not data:
                await self._send_error(writer, "Empty request", request_id)
                return
            
            # Parse request
            try:
                request = json.loads(data.decode('utf-8'))
            except json.JSONDecodeError as e:
                await self._send_error(writer, f"Invalid JSON: {e}", request_id)
                return
            
            # Process request
            response = await self.agent.process(request)
            
            # Send response
            response_data = json.dumps(response).encode('utf-8')
            writer.write(response_data)
            await writer.drain()
            
            logger.info(f"Request {request_id} completed in {time.time() - start_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Request {request_id} failed: {e}")
            await self._send_error(writer, f"Internal server error: {e}", request_id)
        finally:
            writer.close()
            await writer.wait_closed()
    
    async def _send_error(self, writer: asyncio.StreamWriter, message: str, request_id: str):
        error_response = {
            "status": "error",
            "request_id": request_id,
            "error_message": message,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        response_data = json.dumps(error_response).encode('utf-8')
        writer.write(response_data)
        await writer.drain()
    
    async def start_server(self):
        """Start the TCP server"""
        server = await asyncio.start_server(
            self.handle_request,
            self.host,
            self.port
        )
        
        logger.info(f"DocumentImageAgent server running on {self.host}:{self.port}")
        
        async with server:
            try:
                await server.serve_forever()
            except asyncio.CancelledError:
                logger.info("Server shutdown requested")
            finally:
                await self.agent.shutdown()
    
    async def stop_server(self):
        """Stop the server"""
        self._shutdown_event.set()


async def process_user_input():
    """Process input from command line arguments or user input"""
    parser = argparse.ArgumentParser(
        description='Document Image RAG Agent - Production Ready',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single image file
  python script.py --image document.jpg --query "What is this document about?"
  
  # Process base64 image
  python script.py --base64 "base64_string_here" --query "Extract text"
  
  # Interactive mode
  python script.py --interactive
  
  # Start as TCP server
  python script.py --server --port 8080
  
  # Health check
  python script.py --health
  
  # Show example input formats
  python script.py --examples
  
  # Run the example usage function
  python script.py --run-example
        """
    )
    
    parser.add_argument('--image', type=str, help='Path to image file')
    parser.add_argument('--query', type=str, help='Question about the image')
    parser.add_argument('--base64', type=str, help='Base64 encoded image')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--server', action='store_true', help='Start as TCP server')
    parser.add_argument('--port', type=int, default=8000, help='Server port (default: 8000)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host (default: 0.0.0.0)')
    parser.add_argument('--health', action='store_true', help='Perform health check')
    parser.add_argument('--capabilities', action='store_true', help='Show agent capabilities')
    parser.add_argument('--examples', action='store_true', help='Show example input formats')
    parser.add_argument('--run-example', action='store_true', help='Run the example usage function')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Load configuration if provided
    config = {}
    if args.config and os.path.exists(args.config):
        try:
            with open(args.config, 'r') as f:
                config = json.load(f)
            logger.info(f"Loaded configuration from {args.config}")
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
    
    # Create agent
    agent = await create_document_image_agent(
        vector_db=MockVectorDB(),
        rag_model=MockRAGModel(),
        agent_name=config.get('agent_name', 'production_agent'),
        max_image_size=config.get('max_image_size', 10 * 1024 * 1024)
    )
    
    # Handle different modes
    if args.health:
        health = await agent.health_check()
        print(json.dumps(health, indent=2))
    elif args.capabilities:
        capabilities = await agent.get_capabilities()
        print(json.dumps(capabilities, indent=2))
    # elif args.examples:
    #     print("Example Input Formats:")
    #     print("=" * 60)
    #     print(json.dumps(EXAMPLE_INPUT, indent=2))
    #     print("\nRun with --run-example to execute the example.")
    # elif args.run_example:
    #     await example_usage()
    elif args.server:
        # Start TCP server
        server = DocumentImageAgentServer(agent, args.host, args.port)
        
        # Setup signal handlers for graceful shutdown
        def signal_handler():
            logger.info("Received shutdown signal")
            asyncio.create_task(server.stop_server())
        
        loop = asyncio.get_event_loop()
        for sig in [signal.SIGTERM, signal.SIGINT]:
            loop.add_signal_handler(sig, signal_handler)
        
        await server.start_server()
    elif args.interactive:
        await interactive_mode(agent)
    elif args.image or args.base64:
        await process_single_image(agent, args)
    else:
        print("No input provided. Use --help for usage information.")


async def interactive_mode(agent):
    """Interactive mode for multiple inputs"""
    print("=== Document Image RAG Agent - Interactive Mode ===")
    print("Type 'quit' to exit, 'health' for health check, 'capabilities' for agent info")
    
    while True:
        try:
            user_input = input("\nEnter image path or base64 string: ").strip()
            
            if user_input.lower() == 'quit':
                break
            elif user_input.lower() == 'health':
                health = await agent.health_check()
                print("Health check:", json.dumps(health, indent=2))
                continue
            elif user_input.lower() == 'capabilities':
                capabilities = await agent.get_capabilities()
                print("Capabilities:", json.dumps(capabilities, indent=2))
                continue
            elif not user_input:
                continue
            
            query = input("Enter your question about the image (or press enter to skip): ").strip()
            
            # Determine input type
            if user_input.startswith('data:image/') or (len(user_input) > 100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=' for c in user_input)):
                # Base64 input
                input_data = {
                    "base64_image": user_input,
                    "query": query or "What does this image contain?",
                    "filename": "user_input.jpg",
                    "store_in_memory": True,
                }
            elif os.path.exists(user_input):
                # File path input
                input_data = {
                    "image_path": user_input,
                    "query": query or "What does this image contain?",
                    "store_in_memory": True,
                }
            else:
                print("Error: Invalid input. Please provide a valid image path or base64 string.")
                continue
            
            print("Processing...")
            result = await agent.process(input_data)
            print("\n" + "="*50)
            print("RESULT:")
            print(json.dumps(result, indent=2))
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


async def process_single_image(agent, args):
    """Process a single image from command line arguments"""
    input_data = {}
    
    if args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        input_data["image_path"] = args.image
        input_data["filename"] = os.path.basename(args.image)
    elif args.base64:
        input_data["base64_image"] = args.base64
        input_data["filename"] = "input_image.jpg"
    
    input_data["query"] = args.query or "What does this image contain?"
    input_data["store_in_memory"] = True
    
    print("Processing image...")
    result = await agent.process(input_data)
    print(json.dumps(result, indent=2))


# async def example_usage():
#     """
#     Example usage of the DocumentImageAgent - demonstrates processing an image.
#     Output will be displayed in the console/stdout.
#     """
#     print("=" * 60)
#     print("Example Usage: Processing Image with DocumentImageAgent")
#     print("=" * 60)
    
#     agent = await create_document_image_agent()
    
#     # Try to find the image file relative to workspace root or script location
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     # Script is in examples/python_tools/, so workspace root is two levels up
#     workspace_root = os.path.dirname(os.path.dirname(script_dir))
#     image_path = os.path.join(workspace_root, "examples", "python_tools", "example_image.webp")
    
#     # Fallback: try relative to current directory
#     if not os.path.exists(image_path):
#         image_path = "examples/python_tools/example_image.webp"
#     if not os.path.exists(image_path):
#         image_path = "example_image.webp"
    
#     if not os.path.exists(image_path):
#         print(f"\nERROR: Example image file not found at: {image_path}")
#         print("Please ensure the image file exists or update the path in example_usage()")
#         print("\nTried the following paths:")
#         print(f"  1. {os.path.join(workspace_root, 'examples', 'python_tools', 'example_Image.webp')}")
#         print(f"  2. examples/python_tools/example_Image.webp")
#         print(f"  3. example_Image.webp")
#         await agent.shutdown()
#         return
    
#     example_input_1 = {
#         "image_path": image_path,
#         "query": "What is the main topic of this document?",
#         "store_in_memory": True,
#         "filename": "example_image.webp"
#     }
    
#     print("\nExample 1: Processing image from file path")
#     print(f"Image file: {image_path}")
#     print(f"Input: {example_input_1}")
#     print("\nProcessing image...")
    
#     try:
#         result = await agent.process(example_input_1)
#         print("\n" + "=" * 60)
#         print("RESULT:")
#         print("=" * 60)
#         print(json.dumps(result, indent=2))
#         print("\n" + "=" * 60)
#         print("Output Summary:")
#         print(f"  Status: {result.get('status', 'unknown')}")
#         print(f"  Content Type: {result.get('content_type', 'unknown')}")
#         print(f"  Word Count: {result.get('word_count', 0)}")
#         print(f"  Confidence: {result.get('confidence', 0):.2f}")
#         if result.get('extracted_text'):
#             text_preview = result['extracted_text'][:200] + "..." if len(result['extracted_text']) > 200 else result['extracted_text']
#             print(f"  Extracted Text Preview: {text_preview}")
#         if result.get('answer'):
#             print(f"  Answer: {result['answer']}")
#         print("=" * 60)
        
#         # Check if OCR failed due to missing Tesseract
#         if result.get('status') == 'error' and 'ocr_failed' in str(result.get('error_code', '')):
#             print("\n" + "⚠" * 30)
#             print("NOTE: OCR processing failed. This is likely because Tesseract OCR is not installed.")
#             print("To install Tesseract OCR:")
#             print("  - On Fedora/RHEL: sudo dnf install tesseract tesseract-langpack")
#             print("  - On Ubuntu/Debian: sudo apt-get install tesseract-ocr")
#             print("  - On macOS: brew install tesseract")
#             print("  - On Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
#             print("⚠" * 30)
#     except Exception as e:
#         print(f"\nError processing image: {e}")
#         logger.error(f"Example usage failed: {e}", exc_info=True)
    
#     await agent.shutdown()


# # Example input formats documentation
# EXAMPLE_INPUT = {
#     "file_path": {
#         "image_path": "/examples/python_tools/example_Image.webp",
#         "query": "What is this document about?",
#         "store_in_memory": True,
#         "filename": "example_Image.webp"  
#     }
# }


if __name__ == "__main__":
    try:
        asyncio.run(process_user_input())
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)
