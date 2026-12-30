"""Run the frozen recovery module by canonical name before switching to its child."""
import sys

import resume_human100 as recovery


def main(action):
    # The hash-bound recovery script captures h.RUN at import. Loading it again
    # after select_child() would mistake the child's ledger for the parent.
    recovery.select_child()
    recovery.check()
    import human100_results as results
    actions = {"export": results.remote_export, "collect": results.collect,
               "join": results.wait_for_results}
    actions[action]()


if __name__ == "__main__":
    main(sys.argv[1])
