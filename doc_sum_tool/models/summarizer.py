from transformers import pipeline, AutoTokenizer
import torch
from typing import List

class TextSummarizer:
    def __init__(self, model_name: str = "facebook/bart-large-cnn"): # summarizer purpose
        self.model_name = model_name
        self.device = 0 if torch.cuda.is_available() else -1
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the summarization model"""
        try:
            self.summarizer = pipeline(
                "summarization",
                model=self.model_name,
                tokenizer=self.model_name,
                device=self.device
            )
        except Exception as e:
            print(f"Error initializing model: {e}")
            # Fallback to CPU if GPU fails
            self.summarizer = pipeline(
                "summarization",
                model=self.model_name,
                tokenizer=self.model_name,
                device=-1
            )
    
    def _chunk_by_tokens(self, text: str, max_tokens: int = 1024) -> List[str]:
        """Split text into chunks based on token count"""
        # Tokenize the entire text
        tokens = self.tokenizer.encode(text, truncation=False)
        
        chunks = []
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i + max_tokens]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
        
        return chunks
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """
        Summarize text using the selected model
        """
        try:
            # Clean and preprocess text
            text = ' '.join(text.split())
            if not text.strip():
                return "No text content to summarize"
            
            # Tokenize to check length
            tokens = self.tokenizer.encode(text, truncation=False)
            
            # If text is too long, chunk it first
            if len(tokens) > 1024:
                chunks = self._chunk_by_tokens(text)
                return self.summarize_long_document(chunks, max_length, min_length)
            
            # Generate summary for single chunk
            summary = self.summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
                truncation=True
            )
            
            return summary[0]['summary_text']
            
        except Exception as e:
            print(f"Error in summarization: {e}")
            return f"Summarization failed: {str(e)}"
    
    def summarize_long_document(self, text_chunks: List[str], max_length: int = 150, min_length: int = 30) -> str:
        """
        Summarize a long document by processing chunks and combining summaries
        """
        summaries = []
        
        for i, chunk in enumerate(text_chunks):
            print(f"Processing chunk {i+1}/{len(text_chunks)}")
            try:
                # Clean chunk text
                chunk = ' '.join(chunk.split())
                if not chunk.strip():
                    continue
                
                chunk_summary = self.summarizer(
                    chunk,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False,
                    truncation=True
                )
                summaries.append(chunk_summary[0]['summary_text'])
            except Exception as e:
                print(f"Error processing chunk {i+1}: {e}")
                continue
        
        # If we have multiple chunk summaries, combine them
        if len(summaries) > 1:
            combined_text = " ".join(summaries)
            # If the combined summary is still too long, summarize it again
            combined_tokens = self.tokenizer.encode(combined_text, truncation=False)
            if len(combined_tokens) > 1024:
                return self.summarize_text(combined_text, max_length, min_length)
            return combined_text
        
        return summaries[0] if summaries else "No summary generated"