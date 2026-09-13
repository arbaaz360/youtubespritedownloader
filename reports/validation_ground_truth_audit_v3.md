# Validation Ground Truth Audit V3

**Trusted positive instances:** 16
**Trusted negative instances:** 3
**Excluded ambiguous instances:** 687

**Videos represented in holdout:** 18
**Reference/validation leakage:** 0

## Ground Truth Methodology
- **Positives:** Explicitly labeled Varsha instances with >1.5s audio from non-reference videos. (Limited by the number of Varsha instances in non-reference videos)
- **Negatives:** Non-Varsha labeled instances that belong to a STABLE multi-member (>=3) recurring non-Varsha cluster.
- **Leakage Prevention:** Any video present in the Varsha Reference Centroid pool is entirely banned from both positive and negative validation sets.
