# Cases and key literature for Chapter 10

This file collects the applied studies and key references discussed in Section 10.5 Applications and Key Literature of *Starting With What You Have* (revised printing, December 2026). The text is the book's own summary. Full bibliographic entries are in Appendix D of the book.

The studies are cited as examples of the method in use. Their data and code are not redistributed in this repository; check each article for its own data availability statement.

Lundberg and Lee (2017), NeurIPS 30, and Lundberg and colleagues (2020), Nature Machine Intelligence 2, 56–67. The origin of SHAP and the fast TreeSHAP algorithm this book’s implementation uses. Any paper using SHAP must cite them.

Roberts and colleagues (2017), “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure”, Ecography 40(8), 913–929. The paper that established why random cross-validation overstates performance on spatial data and how block CV corrects it. It comes from ecology, but every field working with spatial data cites it. This is the reference to defend your validation approach when a reviewer questions it.

Li (2022), “Extracting spatial effects from machine learning model using local interpretation method”, Computers, Environment, and Urban Systems 96, 101845. Establishes the use of local SHAP to read spatial effects out of a tree model in urban research. The basis for Step 7.

Li (2024), “GeoShapley: A game theory approach to measuring spatial effects in machine learning models”, Annals of the AAG. Extends SHAP for spatial problems, decomposing a prediction into the intrinsic effect of location, the effects of variables, and their interaction. It addresses head-on the interpretive problem created by entering coordinates as features (Section 10.7), and represents the next step beyond this chapter.

On finding work in your own field. Explainable spatial ML has spread quickly through Sustainable Cities and Society, Computers, Environment, and Urban Systems, Landscape and Urban Planning, and Building and Environment, concentrated on urban heat, air quality, and land value modelling. Searching your topic together with “SHAP” or “XGBoost” in those journals will find prior work with comparable data conditions.
