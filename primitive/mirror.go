package primitive

import (
	"fmt"
	"sort"

	"github.com/fogleman/gg"
)

// MirroredShape wraps a base Shape and commits it together with its
// reflection across the vertical axis x = (W-1)/2 (pixel column x maps to
// column W-1-x). The pair is evaluated, mutated and drawn as a single unit:
// mutating a MirroredShape mutates the base shape and the reflection follows
// implicitly. Rasterize returns the exact union of both halves, so pixels on
// or across the axis are never painted (and scored) twice.
type MirroredShape struct {
	Shape Shape
	W     int
}

func NewMirroredShape(shape Shape, w int) *MirroredShape {
	return &MirroredShape{shape, w}
}

func (m *MirroredShape) Rasterize() []Scanline {
	lines := m.Shape.Rasterize()
	n := len(lines)
	if n == 0 {
		return nil
	}
	// fast path: the shape and its reflection cannot overlap when the
	// rightmost covered column mirrors to a column right of it
	maxX2 := 0
	for _, line := range lines {
		maxX2 = maxInt(maxX2, line.X2)
	}
	if m.W-1-maxX2 > maxX2 {
		all := make([]Scanline, 0, n*2)
		all = append(all, lines...)
		for _, line := range lines {
			all = append(all, Scanline{line.Y, m.W - 1 - line.X2, m.W - 1 - line.X1, line.Alpha})
		}
		return all
	}
	all := make([]Scanline, 0, n*2)
	all = append(all, lines...)
	for _, line := range lines {
		all = append(all, Scanline{line.Y, m.W - 1 - line.X2, m.W - 1 - line.X1, line.Alpha})
	}
	return unionScanlines(all)
}

func (m *MirroredShape) Copy() Shape {
	return &MirroredShape{m.Shape.Copy(), m.W}
}

func (m *MirroredShape) Mutate() {
	m.Shape.Mutate()
}

func (m *MirroredShape) Draw(dc *gg.Context, scale float64) {
	m.Shape.Draw(dc, scale)
	dc.Push()
	dc.Translate(float64(m.W-1), 0)
	dc.Scale(-1, 1)
	m.Shape.Draw(dc, scale)
	dc.Pop()
}

func (m *MirroredShape) SVG(attrs string) string {
	s := m.Shape.SVG(attrs)
	return fmt.Sprintf("%s\n<g transform=\"translate(%d 0) scale(-1 1)\">%s</g>",
		s, m.W-1, s)
}

// unionScanlines merges a set of possibly overlapping scanlines into an
// equivalent set that covers no pixel twice. Where spans overlap, the
// maximum alpha wins.
func unionScanlines(lines []Scanline) []Scanline {
	if len(lines) == 0 {
		return lines
	}
	sort.Slice(lines, func(i, j int) bool {
		if lines[i].Y != lines[j].Y {
			return lines[i].Y < lines[j].Y
		}
		return lines[i].X1 < lines[j].X1
	})
	out := make([]Scanline, 0, len(lines))
	i := 0
	for i < len(lines) {
		j := i + 1
		for j < len(lines) && lines[j].Y == lines[i].Y {
			j++
		}
		out = appendUnionRow(out, lines[i:j])
		i = j
	}
	return out
}

// appendUnionRow appends the union of one row's spans (sorted by X1) to out.
func appendUnionRow(out, row []Scanline) []Scanline {
	y := row[0].Y
	// span boundary coordinates
	var xs []int
	for _, line := range row {
		xs = append(xs, line.X1, line.X2+1)
	}
	sort.Ints(xs)
	xs = uniqueInts(xs)
	for k := 0; k+1 < len(xs); k++ {
		x1, x2 := xs[k], xs[k+1]-1
		var alpha uint32
		covered := false
		for _, line := range row {
			if line.X1 <= x1 && x1 <= line.X2 {
				alpha = maxUint32(alpha, line.Alpha)
				covered = true
			}
		}
		if !covered {
			continue
		}
		if n := len(out); n > 0 && out[n-1].Y == y &&
			out[n-1].X2 == x1-1 && out[n-1].Alpha == alpha {
			out[n-1].X2 = x2
		} else {
			out = append(out, Scanline{y, x1, x2, alpha})
		}
	}
	return out
}

func uniqueInts(xs []int) []int {
	out := xs[:0]
	for i, x := range xs {
		if i == 0 || x != xs[i-1] {
			out = append(out, x)
		}
	}
	return out
}

func maxUint32(a, b uint32) uint32 {
	if a > b {
		return a
	}
	return b
}
