# Defect severity rubric

Every label in `defects.csv` follows these rules. They come from the fictional
NorthStar inspection documents in the
[QC Inspection Assistant](https://github.com/BontoJamesRod/qc-inspection-assistant)
project, plus their general definitions for products those documents don't cover.

## Critical
Could injure the user, is a health hazard, or breaks a safety rule.
- Sharp objects or edges that can cut: broken needles, staples, pins, sharp metal or glass
- Children's products: neck drawstrings, small parts that detach (buttons, beads, eyes,
  snaps), sharp zippers, button batteries that can be reached
- Electrical safety: hi-pot breakdown or flashover, earth continuity above 0.1 ohm,
  damaged cord insulation, exposed live parts, shock, smoke or fire, kettle that does
  not switch off, handles above 55 °C
- Structural failure under normal use (a ladder, chair or handle that breaks)
- Missing safety warnings (for example the suffocation warning on large polybags)
- Contamination that is a health risk (mold in a cosmetic)

## Major
Not dangerous, but the customer would likely return it, or it is unfit for its purpose
or can't be sold or received.
- Any hole; open seams over 1 cm; broken thread at stress points; 2+ skipped stitches
  on a visible seam; more than 5 untrimmed threads on one item
- Stains, scratches, dents, puckering or shading **visible at arm's length**
- Wrong or missing size/care/rating label; missing certification mark; wrong plug type
- Doesn't work: dead on arrival, stuck zipper, abnormal noise, leaks, broken after drop test
- Measurements out of tolerance by more than double; housing gaps over 1 mm
- Logistics: carton over 20 kg, missing/wrong shipping marks, barcode that doesn't scan,
  crushed retail box, carton moisture over 12%
- Missing parts (a puzzle missing pieces, missing hardware)

## Minor
Below the quality standard but doesn't affect use, and isn't noticeable at arm's length.
- Untrimmed threads over 1 cm (5 or fewer); a single skipped stitch; open seams of 1 cm
  or less in hidden areas
- Marks, stains, scratches or puckering **only visible on close inspection**
- Housing gaps from 0.5 to 1 mm; carton size off by more than 1 cm
- Missing user manual or warranty card; small print or placement errors
- Cosmetic packaging issues that don't stop the product from being sold

## Tie-breakers
1. If a defect fits two levels, use the more severe one.
2. On a children's product, a part that detaches and is small enough to swallow is
   critical; a large part that detaches is major.
3. "Visible at arm's length" (about 1 meter) separates major from minor for cosmetic defects.
