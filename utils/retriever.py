from typing import Dict, Any, List, Optional
from rank_bm25 import BM25Okapi
from database import VectorHelper, SettingHelper
from database.schemas import Vectors
from dto import RetriverResult
from pydantic import BaseModel


class HybridResults(BaseModel):
    l2distance: List[RetriverResult]
    similarity: List[RetriverResult]
    bm25: List[RetriverResult]


class Retriever:
    """
    Service for retrieving relevant document chunks using hybrid BM25 + Vector search
    """
    
    def __init__(self):
        self._vectors = VectorHelper()
        self._setting_helper = SettingHelper()
        self._settings = None
    
    async def initialize_settings(self):
        """Initialize settings if needed"""
        if self._settings is None:
            self._settings = self._setting_helper.getSettings()
    
    def _getAllFiles(self, ownerId: str):
        allFiles = self._vectors.getFilesByOwner(ownerId)
        if not isinstance(allFiles, list) or len(allFiles) < 1:
            return None
        return allFiles

    def _getAllChunks(self, ownerId: str) -> List[Vectors]:
        files = self._getAllFiles(ownerId)
        if not files:
            return []

        result = []
        for file in files:
            chunks = self._vectors.getEmbeddings(file.id)
            if isinstance(chunks, list):
                result.extend(chunks)
        return result

    def _loadBM25(self, ownerId: str):
        chunks = self._getAllChunks(ownerId)
        if not chunks:
            chunks = []
        chunkres = [chunk.content.lower().split() for chunk in chunks]
        return BM25Okapi(chunkres), chunks

    def _l2distance(self, query: any, ownerId: str) -> List[RetriverResult]:
        files = self._getAllFiles(ownerId)
        if not files:
            return []
            
        fileIds = [f.id for f in files]
        l2results = self._vectors.l2distance(
            query, self._settings.ragSize, fileIds)

        return list(filter(lambda p: p.rate >= (
            (100 - self._settings.ragRate) / 100), l2results))

    def _similarity(self, query: any, ownerId: str) -> List[RetriverResult]:
        files = self._getAllFiles(ownerId)
        if not files:
            return []
            
        fileIds = [f.id for f in files]
        simResults = self._vectors.cosine_similarity(
            query, self._settings.ragSize, fileIds)

        return sorted(
            filter(lambda p: p.rate >= (
                self._settings.ragRate / 100), simResults),
            key=lambda p: p.rate,
            reverse=True
        )

    async def retrieve_relevant_chunks(self, owner_id: str, query: str, query_embedding: List[float]) -> Dict[str, Any]:
        """
        Execute hybrid retrieval using BM25 + vector search
        
        Args:
            owner_id: Owner ID for retrieval
            query: Search query
            query_embedding: Query embedding vector
            
        Returns:
            Dictionary with relevant_chunks and retrieval_scores
        """
        try:
            # Initialize settings if needed
            await self.initialize_settings()
            
            # Run hybrid retrieval
            results = self._run_hybrid_retrieval(owner_id, query, query_embedding)
            
            # Combine and format results for state
            relevant_chunks = []
            retrieval_scores = []
            
            # Combine results from all methods
            all_results = []
            all_results.extend(results.bm25[:self._settings.ragSize // 3])
            all_results.extend(results.similarity[:self._settings.ragSize // 3])
            all_results.extend(results.l2distance[:self._settings.ragSize // 3])
            
            # Remove duplicates by content and sort by score
            seen_content = set()
            for result in all_results:
                if result.content not in seen_content:
                    seen_content.add(result.content)
                    relevant_chunks.append({
                        "id": result.id,
                        "fileId": result.fileId,
                        "content": result.content,
                        "score": result.rate,
                        "data": getattr(result, '_data', None)
                    })
                    retrieval_scores.append(result.rate)
            
            # Sort by score descending
            sorted_indices = sorted(range(len(retrieval_scores)), 
                                  key=lambda i: retrieval_scores[i], 
                                  reverse=True)
            relevant_chunks = [relevant_chunks[i] for i in sorted_indices]
            retrieval_scores = [retrieval_scores[i] for i in sorted_indices]
            
            # Take top results based on ragSize
            relevant_chunks = relevant_chunks[:self._settings.ragSize]
            retrieval_scores = retrieval_scores[:self._settings.ragSize]
            
            return {
                "relevant_chunks": relevant_chunks,
                "retrieval_scores": retrieval_scores,
                "owner_id": owner_id
            }
            
        except Exception as e:
            print(f"Retrieval error: {e}")
            return {
                "relevant_chunks": [],
                "retrieval_scores": []
            }
    
    def _run_hybrid_retrieval(self, ownerId: str, query: str, embed: any) -> HybridResults:
        """Run the hybrid retrieval pipeline"""
        bm25, all_chunks = self._loadBM25(ownerId)
        user_input = query.lower().split()

        if not all_chunks:
            return HybridResults(l2distance=[], similarity=[], bm25=[])

        # BM25 retrieval
        docs = [
            RetriverResult(
                id=str(chunk.id),
                fileId=str(chunk.fileId),
                content=chunk.content,
                rate=score,
                _data=chunk.data
            )
            for chunk, score in zip(all_chunks, bm25.get_scores(user_input))
        ]
        bm25result = sorted(docs, key=lambda x: x.rate, reverse=True)[:self._settings.ragSize]

        # Vector-based retrieval
        l2result = self._l2distance(embed, ownerId)
        simResult = self._similarity(embed, ownerId)

        return HybridResults(
            l2distance=l2result,
            similarity=simResult,
            bm25=bm25result
        )
    
    async def get_embedding_dimension(self) -> int:
        """Get the embedding dimension used by the vector store"""
        # Return the dimension of your embeddings (e.g., 1536 for ADA-002)
        return 1536