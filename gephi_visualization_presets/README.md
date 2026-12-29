# Gephi Visualization Presets

Visualization seed `42` restores the authored University A and University B overview
states used by the university science-to-technology case study. Each compressed
preset stores the final ForceAtlas2 coordinates, layout configuration, display
configuration, source graph hash, and capture provenance.

The runtime reads node size and semantic colors from the matching registered
GEXF. Replay is rejected when the dataset, variant, graph counts, or SHA-256
hash differs. Opening a registered graph without an explicit visualization seed
continues to use the plain graph workflow.
