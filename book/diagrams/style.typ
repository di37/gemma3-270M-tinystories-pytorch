// Shared Fletcher style for the book's diagrams (brand colours and fonts).
// Each diagram file is named after its Mermaid block's hash and is included
// by the generated chapter in place of that block; see book/README.md.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "/theme/brand.typ": navy, teal, ice, white, gray, figure-font, mono-font

#let node-text-size = 8pt
#let edge-text-size = 7pt
#let group-text-size = 7.5pt

// A diagram with the brand look: ice boxes, teal outlines, navy arrows.
#let brand-diagram(..args) = {
  set text(font: figure-font, size: node-text-size, fill: navy)
  set par(justify: false, leading: 0.45em)
  diagram(
    node-fill: ice,
    node-stroke: 0.7pt + teal,
    node-corner-radius: 3pt,
    node-inset: 5pt,
    node-shape: fletcher.shapes.rect,
    edge-stroke: 0.7pt + navy,
    edge-corner-radius: 4pt,
    mark-scale: 80%,
    label-sep: 3pt,
    ..args,
  )
}

// A script or file name on an edge, in the code font.
#let script(body) = text(font: mono-font, size: edge-text-size, fill: navy, body)

// A plain-language edge label.
#let note(body) = text(font: figure-font, size: edge-text-size, style: "italic", fill: gray, body)

// A dashed frame around several nodes, its title sitting on the top border
// like a legend (moved up by the frame inset so it never covers a member).
#let group-inset = 9pt
#let group(members, title, name: none) = node(
  enclose: members,
  align(top + left, move(dx: 4pt, dy: -group-inset - 0.75em,
    box(fill: white, inset: (x: 3pt, y: 1.5pt),
      text(font: mono-font, size: group-text-size, fill: teal, weight: "bold", title)))),
  name: name,
  fill: white,
  stroke: (paint: teal, thickness: 0.8pt, dash: "dashed"),
  inset: group-inset,
  snap: -1,
  layer: -1,
)

// An invisible node that only widens a group's frame (so the frame's title
// stays clear of the edges running down its middle).
#let spacer(pos, width, name) = node(pos, none, name: name, width: width,
  stroke: none, fill: none, snap: false)
