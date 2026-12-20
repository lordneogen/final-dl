# Validate and recover an existing prefix of a partial inference output.
import json

def read_prefix(path, complaints, method, seed, requested_batch_size):
    """Restore only a contiguous prefix matching the current experiment inputs."""
    rows=[]
    with open(path,encoding="utf-8") as handle:
        for i,line in enumerate(handle):
            try:
                row=json.loads(line)
                if (i>=len(complaints) or str(row["id"])!=str(complaints[i]["id"])
                    or row["method"]!=method or row["seed"]!=seed
                    or row.get("requested_batch_size")!=requested_batch_size):
                    return []
            except (ValueError,KeyError,TypeError):
                break
            rows.append(row)
    return rows
