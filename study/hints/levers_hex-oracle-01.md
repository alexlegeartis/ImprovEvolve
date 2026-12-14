EXPERT HYPOTHESIS [HEX-ORACLE-01]
This hypothesis may be incomplete or wrong. Treat it as an optional direction,
not as a required patch. Propose the smallest code mutation that tests one
aspect of it. Preserve unrelated logic. The validator, not the wording of the
hint, determines whether the mutation survives.

Test replacing L-BFGS-B with SLSQP, adding a softer initial penalty stage,
relaxing the center and angle bounds, and increasing the final iteration
budget and convergence precision. Treat each element as separable and
retain only validated changes.
