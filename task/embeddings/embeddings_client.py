import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = DIAL_EMBEDDINGS.format(
            model=deployment_name
        )
        self._api_key = api_key

    def get_embeddings(self, input_list: list[str], dimensions: int = None) -> dict[int, list[float]]:
        """
        Generate embeddings for input list of texts.
        
        Args:
            input_list: List of text strings to generate embeddings for
            dimensions: Optional number of dimensions for the embeddings (default: model default)
        
        Returns:
            Dictionary mapping index from input list to embedding vector (list of floats)
        """
        if not input_list:
            raise ValueError("Input list cannot be empty")

        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json"
        }
        
        request_data = {
            "input": input_list
        }
        
        # Add dimensions if specified
        if dimensions is not None:
            request_data["dimensions"] = dimensions

        response = requests.post(
            url=self._endpoint,
            headers=headers,
            json=request_data,
            timeout=60
        )

        if response.status_code == 200:
            data = response.json()
            embeddings_data = data.get("data", [])
            
            if not embeddings_data:
                raise ValueError("No embeddings data in the response")
            
            # Create dictionary mapping index to embedding vector
            result = {}
            for item in embeddings_data:
                index = item.get("index")
                embedding = item.get("embedding")
                if index is not None and embedding is not None:
                    result[index] = embedding
            
            return result
        else:
            raise Exception(f"HTTP {response.status_code}: {response.text}")


# Hint:
#  Response JSON:
#  {
#     "data": [
#         {
#             "embedding": [
#                 0.19686688482761383,
#                 ...
#             ],
#             "index": 0,
#             "object": "embedding"
#         }
#     ],
#     ...
#  }
