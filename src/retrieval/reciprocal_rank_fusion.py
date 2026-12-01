
def reciprocal_rank_fusion(result_lists, top_k=5, k=60):

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if k < 0:
        raise ValueError("k cannot be negative")

    # strores each chunk with its rrf score
    fused_results = {}

    for results in result_lists:
        # prevent duplicates inside the same list
        seen_in_list = set()

        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id in seen_in_list:
                continue

            seen_in_list.add(chunk_id)

            # first time to see this chunk (has no score)
            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result, # store every attribute in the chunk
                    "rrf_score": 0.0
                }
            # calculate rrf score
            fused_results[chunk_id]["rrf_score"] += 1 / (k + rank)

    # sort based on the rrf score
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]
