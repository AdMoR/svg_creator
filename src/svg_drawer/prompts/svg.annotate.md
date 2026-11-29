You are describing an image so that an artist could redraw it from the text alone. Look only at the image.

Write:
1. `description`: a detailed, purely visual description (60-200 words). Never mention "SVG", "icon file", "vector", or coordinates.
2. `short_prompt`: a version of at most 15 words.
3. `rubric`: 5 to 15 atomic, visually checkable statements R1..Rn, each TRUE for this image. Rules:
   - Atomic: one fact per item ("The beak is orange" and "the beak points right" are two items).
   - Checkable from a 384 px render by someone who has not read the description. No mood or intent words.
   - Robust to valid redraws: use relative positions ("upper left", "left of") and color families ("yellow", not hex codes).
   - Order: main subject, key parts, colors, layout/relations, background.
   - Scale the number of items with complexity. Each item has a category: object|count|color|shape|position|relation|style|background.
   - No negations.
4. `tags`: visual_complexity, element_count, color_complexity, spatial_relations, style, domain, abstraction.

Return only JSON matching the schema.
