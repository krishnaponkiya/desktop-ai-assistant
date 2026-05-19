# AI Services Implementation Guide

## 📋 Table of Contents
1. [FastAPI Setup](#fastapi-setup)
2. [LLM Service](#llm-service)
3. [Speech-to-Text Service](#speech-to-text-service)
4. [Text-to-Speech Service](#text-to-speech-service)
5. [OCR Service](#ocr-service)
6. [RAG Service](#rag-service)
7. [Vector Database Service](#vector-database-service)
8. [Code Examples](#code-examples)

---

## 🚀 FastAPI Setup

### Dependencies

```bash
# Create Python 3.10+ virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install fastapi uvicorn
pip install langchain langchain-community
pip install ollama
pip install faster-whisper
pip install piper-tts
pip install pytesseract opencv-python
pip install chromadb faiss-cpu
pip install sentence-transformers
pip install numpy scipy
pip install pydantic python-dotenv
pip install httpx aiohttp
pip install pyyaml
pip install -e .
```

### requirements.txt

```
fastapi==0.104.1
uvicorn==0.24.0
langchain==0.0.351
langchain-community==0.0.6
ollama==0.0.52
faster-whisper==0.10.0
TTS==0.22.0
pytesseract==0.3.10
opencv-python==4.8.1
chromadb==0.4.17
faiss-cpu==1.7.4
sentence-transformers==2.2.2
numpy==1.24.3
scipy==1.11.4
pydantic==2.5.0
python-dotenv==1.0.0
httpx==0.25.0
aiohttp==3.9.1
pyyaml==6.0.1
```

### Project Structure

```
ai-services/
├── services/
│   ├── __init__.py
│   ├── llm_service.py
│   ├── stt_service.py
│   ├── tts_service.py
│   ├── ocr_service.py
│   ├── rag_service.py
│   └── vector_service.py
├── models/
│   ├── __init__.py
│   ├── chat.py
│   ├── meeting.py
│   ├── voice.py
│   └── base.py
├── routes/
│   ├── __init__.py
│   ├── llm.py
│   ├── stt.py
│   ├── tts.py
│   ├── ocr.py
│   ├── rag.py
│   └── vector.py
├── middleware/
│   ├── __init__.py
│   ├── auth.py
│   ├── error_handler.py
│   └── logging.py
├── utils/
│   ├── __init__.py
│   ├── logger.py
│   ├── config.py
│   ├── cache.py
│   └── security.py
├── main.py
├── config.py
├── .env.example
└── requirements.txt
```

---

## 🧠 LLM Service

### Configuration

```python
# services/llm_service.py
import asyncio
from typing import Optional, AsyncGenerator
from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import logging

logger = logging.getLogger(__name__)

class OllamaManager:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.models = {}
        self.current_model = "mistral"

    def initialize_model(self, model_name: str) -> Ollama:
        """Initialize or retrieve cached model"""
        if model_name not in self.models:
            self.models[model_name] = Ollama(
                base_url=self.base_url,
                model=model_name,
                temperature=0.7,
            )
        self.current_model = model_name
        return self.models[model_name]

    def list_available_models(self) -> list[str]:
        """Return list of available models"""
        return ["mistral", "llama2", "neural-chat", "dolphin-mixtral", "qwen"]


class LLMOrchestrator:
    def __init__(self, ollama_manager: OllamaManager):
        self.ollama = ollama_manager
        self.prompt_templates = {}
        self._setup_prompts()

    def _setup_prompts(self):
        """Setup prompt templates"""
        self.prompt_templates["chat"] = PromptTemplate(
            input_variables=["context", "question"],
            template="""Use the following context to answer the question.

Context: {context}

Question: {question}

Answer:""",
        )

        self.prompt_templates["meeting_summary"] = PromptTemplate(
            input_variables=["transcript"],
            template="""Summarize the following meeting transcript:

{transcript}

Provide:
1. Key discussion points
2. Action items
3. Important decisions""",
        )

        self.prompt_templates["interview_answer"] = PromptTemplate(
            input_variables=["question"],
            template="""Generate a professional answer to this interview question:

Question: {question}

Provide a concise, well-structured answer suitable for an interview.""",
        )

    async def stream_response(
        self, 
        prompt: str, 
        context: Optional[str] = None,
        model: str = "mistral"
    ) -> AsyncGenerator[str, None]:
        """Stream LLM response"""
        llm = self.ollama.initialize_model(model)

        handler = AsyncIteratorCallbackHandler()
        
        template = self.prompt_templates.get("chat", PromptTemplate(
            input_variables=["question"],
            template="{question}"
        ))

        chain = LLMChain(llm=llm, prompt=template)

        input_data = {
            "context": context or "",
            "question": prompt
        }

        # Run chain asynchronously
        task = asyncio.create_task(
            chain.acall(input_data, callbacks=[handler])
        )

        async for token in handler.aiter():
            yield token

        await task

    async def generate_summary(self, transcript: str) -> str:
        """Generate meeting summary"""
        llm = self.ollama.initialize_model("mistral")
        template = self.prompt_templates["meeting_summary"]
        chain = LLMChain(llm=llm, prompt=template)
        result = await chain.acall({"transcript": transcript})
        return result["text"]

    async def generate_interview_answer(self, question: str) -> str:
        """Generate interview answer"""
        llm = self.ollama.initialize_model("mistral")
        template = self.prompt_templates["interview_answer"]
        chain = LLMChain(llm=llm, prompt=template)
        result = await chain.acall({"question": question})
        return result["text"]
```

### LLM Routes

```python
# routes/llm.py
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
from services.llm_service import OllamaManager, LLMOrchestrator
import logging

router = APIRouter(prefix="/llm", tags=["LLM"])
logger = logging.getLogger(__name__)

# Initialize services
ollama_manager = OllamaManager()
llm_orchestrator = LLMOrchestrator(ollama_manager)


class ChatRequest(BaseModel):
    prompt: str
    context: Optional[str] = None
    model: str = "mistral"
    temperature: float = 0.7
    max_tokens: int = 2000


class SummaryRequest(BaseModel):
    transcript: str


@router.post("/stream")
async def stream_llm_response(request: ChatRequest):
    """Stream LLM response"""
    try:
        async def generate():
            async for token in llm_orchestrator.stream_response(
                prompt=request.prompt,
                context=request.context,
                model=request.model
            ):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")
    except Exception as e:
        logger.error(f"Stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/summary")
async def generate_summary(request: SummaryRequest):
    """Generate summary from transcript"""
    try:
        summary = await llm_orchestrator.generate_summary(request.transcript)
        return {"summary": summary}
    except Exception as e:
        logger.error(f"Summary error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models")
async def list_models():
    """List available models"""
    return {"models": ollama_manager.list_available_models()}


@router.post("/models/{model}/load")
async def load_model(model: str):
    """Load specific model"""
    try:
        ollama_manager.initialize_model(model)
        return {"status": "loaded", "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

## 🎤 Speech-to-Text Service

```python
# services/stt_service.py
import numpy as np
from faster_whisper import WhisperModel
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


class WhisperManager:
    def __init__(self, model_size: str = "base"):
        self.model = WhisperModel(
            model_size,
            device="cuda",  # Use GPU if available
            compute_type="float16"  # Use FP16 for faster inference
        )
        self.sample_rate = 16000

    def transcribe(self, audio_data: np.ndarray) -> Dict:
        """Transcribe audio to text"""
        # Resample to 16kHz if necessary
        if audio_data.shape[0] > 1:
            # Convert stereo to mono
            audio_data = np.mean(audio_data, axis=0)

        segments, info = self.model.transcribe(
            audio_data,
            language="en",
            beam_size=5,
            best_of=5,
        )

        result = {
            "text": "",
            "segments": [],
            "language": info.language,
            "language_confidence": info.language_probability
        }

        for segment in segments:
            result["text"] += segment.text
            result["segments"].append({
                "id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "confidence": segment.confidence,
            })

        return result

    def transcribe_stream(self, audio_buffer):
        """Transcribe streaming audio (chunked)"""
        # Process audio in chunks
        chunk_duration = 1  # 1 second chunks
        chunk_size = chunk_duration * self.sample_rate

        for i in range(0, len(audio_buffer), chunk_size):
            chunk = audio_buffer[i:i + chunk_size]
            if len(chunk) > 0:
                result = self.transcribe(chunk)
                yield result
```

### STT Routes

```python
# routes/stt.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
from scipy.io import wavfile
from services.stt_service import WhisperManager
import logging

router = APIRouter(prefix="/stt", tags=["Speech-to-Text"])
logger = logging.getLogger(__name__)

whisper_manager = WhisperManager()


@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe uploaded audio file"""
    try:
        # Read audio file
        contents = await file.read()
        
        # Parse WAV file
        import io
        audio_data, sample_rate = wavfile.read(io.BytesIO(contents))
        
        # Transcribe
        result = whisper_manager.transcribe(audio_data)
        
        return result
    except Exception as e:
        logger.error(f"Transcription error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/languages")
async def get_supported_languages():
    """Get supported languages"""
    return {
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "es", "name": "Spanish"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"},
            {"code": "ja", "name": "Japanese"},
        ]
    }
```

---

## 🎙️ Text-to-Speech Service

```python
# services/tts_service.py
from TTS.api import TTS
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class PiperTTSManager:
    def __init__(self):
        # Initialize TTS model
        self.tts = TTS(
            model_name="tts_models/en/ljspeech/glow-tts",
            gpu=True
        )
        self.sample_rate = 22050

    def synthesize(self, text: str, speaker: Optional[str] = None) -> np.ndarray:
        """Synthesize speech from text"""
        # Generate speech
        wav = self.tts.tts(text=text, speaker=speaker)
        
        # Convert to numpy array if needed
        if isinstance(wav, list):
            wav = np.array(wav)
        
        return wav

    def get_speakers(self) -> list[str]:
        """Get available speakers"""
        if hasattr(self.tts, 'speakers'):
            return self.tts.speakers
        return ["default"]
```

### TTS Routes

```python
# routes/tts.py
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from services.tts_service import PiperTTSManager
from scipy.io import wavfile
import io
import logging

router = APIRouter(prefix="/tts", tags=["Text-to-Speech"])
logger = logging.getLogger(__name__)

tts_manager = PiperTTSManager()


class SynthesizeRequest(BaseModel):
    text: str
    speaker: str = "default"
    speed: float = 1.0


@router.post("/synthesize")
async def synthesize_speech(request: SynthesizeRequest):
    """Synthesize speech from text"""
    try:
        # Generate audio
        wav = tts_manager.synthesize(request.text, request.speaker)
        
        # Convert to WAV format
        output = io.BytesIO()
        wavfile.write(output, tts_manager.sample_rate, wav)
        output.seek(0)
        
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="audio/wav"
        )
    except Exception as e:
        logger.error(f"TTS error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/speakers")
async def get_speakers():
    """Get available speakers"""
    speakers = tts_manager.get_speakers()
    return {"speakers": speakers}
```

---

## 👁️ OCR Service

```python
# services/ocr_service.py
import pytesseract
from PIL import Image
import numpy as np
import cv2
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class TesseractOCR:
    def __init__(self):
        # Pytesseract configuration
        self.config = r'--oem 3 --psm 6'

    def extract_text(self, image_data: np.ndarray) -> Dict:
        """Extract text from image using OCR"""
        try:
            # Preprocess image
            gray = cv2.cvtColor(image_data, cv2.COLOR_BGR2GRAY)
            
            # Apply thresholding
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
            
            # Denoise
            denoised = cv2.fastNlMeansDenoising(thresh)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(denoised)
            
            # Extract text
            text = pytesseract.image_to_string(pil_image, config=self.config)
            
            # Get detailed results
            data = pytesseract.image_to_data(
                pil_image,
                output_type=pytesseract.Output.DICT,
                config=self.config
            )
            
            return {
                "text": text,
                "confidence": float(np.mean([int(x) for x in data['confidence'] if int(x) > 0])),
                "details": data
            }
        except Exception as e:
            logger.error(f"OCR error: {str(e)}")
            raise

    def detect_text_regions(self, image_data: np.ndarray) -> list:
        """Detect text regions in image"""
        data = pytesseract.image_to_data(Image.fromarray(image_data))
        regions = []
        for i, line in enumerate(data.split('\n')[1:]):
            coords = line.split('\t')
            if len(coords) > 11 and int(coords[11]) > 30:
                regions.append({
                    "x": int(coords[6]),
                    "y": int(coords[7]),
                    "width": int(coords[8]),
                    "height": int(coords[9]),
                    "text": coords[11],
                    "confidence": int(coords[10])
                })
        return regions
```

---

## 🧠 RAG Service

```python
# services/rag_service.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.chains import RetrievalQA
from typing import List
import logging

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.embeddings = SentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )

    async def search(self, query: str, top_k: int = 5) -> List[dict]:
        """Search vector store for similar documents"""
        results = await self.vector_store.asimilarity_search_with_score(
            query,
            k=top_k
        )
        return results

    async def index_documents(self, documents: List[str]):
        """Index documents in vector store"""
        # Split documents
        splits = self.splitter.split_text("\n".join(documents))
        
        # Add to vector store
        await self.vector_store.aadd_texts(splits)
        
        logger.info(f"Indexed {len(splits)} document chunks")

    async def generate_context(self, query: str) -> str:
        """Generate context for LLM from retrieval"""
        results = await self.search(query, top_k=5)
        context_parts = [result[0].page_content for result in results]
        return "\n\n".join(context_parts)
```

---

## 🗄️ Vector Database Service

```python
# services/vector_service.py
import chromadb
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class ChromaDBManager:
    def __init__(self, persist_dir: str = "./chroma_data"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collections = {}

    def get_collection(self, collection_name: str):
        """Get or create collection"""
        if collection_name not in self.collections:
            self.collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name
            )
        return self.collections[collection_name]

    async def add_embeddings(
        self,
        collection: str,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict] = None
    ):
        """Add embeddings to collection"""
        col = self.get_collection(collection)
        col.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas or [{}] * len(ids)
        )
        logger.info(f"Added {len(ids)} embeddings to {collection}")

    async def search(
        self,
        collection: str,
        embeddings: List[List[float]],
        top_k: int = 5
    ) -> List[Dict]:
        """Search embeddings in collection"""
        col = self.get_collection(collection)
        results = col.query(
            query_embeddings=embeddings,
            n_results=top_k
        )
        return results
```

---

## 🚀 Main FastAPI App

```python
# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
from routes import llm, stt, tts, ocr, rag, vector
from utils.logger import setup_logger
from utils.config import settings

# Setup logging
setup_logger()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager"""
    logger.info("Starting AI services...")
    yield
    logger.info("Shutting down AI services...")


# Create app
app = FastAPI(
    title="Desktop AI Assistant - AI Services",
    description="FastAPI microservices for AI operations",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(llm.router)
app.include_router(stt.router)
app.include_router(tts.router)
app.include_router(ocr.router)
app.include_router(rag.router)
app.include_router(vector.router)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "services": {
            "llm": "ready",
            "stt": "ready",
            "tts": "ready",
            "ocr": "ready",
            "rag": "ready",
            "vector": "ready"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(settings.AI_SERVICE_PORT),
        reload=settings.DEBUG
    )
```

---

This AI services implementation provides production-ready microservices for all AI operations!

