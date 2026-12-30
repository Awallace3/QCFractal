import json

# This script returns the programs in qcengine that can run several inputs in a single process,
# as a dictionary of {program: maximum batch size}
# Like qcengine_list.py, it is meant to be run in the environment used for computation. Versions of
# qcengine without compute_batch result in an empty dictionary (and therefore no batching)

if __name__ == "__main__":
    limits = {}

    try:
        import qcengine

        if hasattr(qcengine, "compute_batch"):
            for name in qcengine.list_available_programs():
                limits[name] = getattr(qcengine.get_program(name), "max_batch_size", 1)

    except ImportError:
        pass

    print(json.dumps({k: v for k, v in limits.items() if v > 1}))
