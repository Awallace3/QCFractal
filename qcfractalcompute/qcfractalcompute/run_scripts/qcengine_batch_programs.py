import json

# This script returns the list of programs in qcengine that can run several inputs together
# Like qcengine_list.py, it is meant to be run in the environment used for computation. Versions of
# qcengine without compute_batch result in an empty list (and therefore no batching)

if __name__ == "__main__":
    programs = []

    try:
        import qcengine

        if hasattr(qcengine, "compute_batch"):
            for name in qcengine.list_available_programs():
                if getattr(qcengine.get_program(name), "default_batch_size", 1) > 1:
                    programs.append(name)

    except ImportError:
        pass

    print(json.dumps(programs))
