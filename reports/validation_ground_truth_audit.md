# Validation Ground Truth Audit

**Trusted positive instances:** 16
**Trusted negative instances:** 27
**Excluded ambiguous instances:** 480

**Videos represented in holdout:** 38
**Reference/validation leakage:** 0

## Ground Truth Methodology
- **Positives:** Explicitly labeled Varsha instances with >3s audio from non-reference videos.
- **Negatives:** Non-Varsha labeled instances that co-occur with a strong Varsha in the exact same video, proving they are a distinct speaker track.
- **Leakage Prevention:** Any video present in the Varsha Reference Centroid pool is entirely banned from both positive and negative validation sets.
