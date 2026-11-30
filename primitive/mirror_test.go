package primitive

import (
	"image"
	"image/color"
	"math"
	"math/rand"
	"strings"
	"testing"
)

// makeTarget builds a deterministic, deliberately asymmetric target image.
func makeTarget(w, h int) *image.RGBA {
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r := uint8((x*50 + y*17 + 30) % 256)
			g := uint8((x*x*31 + y*70 + 10) % 256)
			b := uint8((x*13 + y*y*91 + 200) % 256)
			im.SetRGBA(x, y, color.RGBA{r, g, b, 255})
		}
	}
	return im
}

func newTestModel(w, h int, mirror bool, seed int64) *Model {
	target := makeTarget(w, h)
	model := NewModel(target, MakeHexColor("808080"), 64, 1)
	model.Mirror = mirror
	for i, worker := range model.Workers {
		worker.Rnd = rand.New(rand.NewSource(seed + int64(i)))
	}
	return model
}

// checkCurrentSymmetry asserts the image is symmetric about the vertical axis.
func checkCurrentSymmetry(t *testing.T, im *image.RGBA) {
	t.Helper()
	size := im.Bounds().Size()
	w, h := size.X, size.Y
	for y := 0; y < h; y++ {
		for x := 0; x < w/2; x++ {
			a := im.RGBAAt(x, y)
			b := im.RGBAAt(w-1-x, y)
			if a != b {
				t.Fatalf("asymmetric pixels at (%d,%d)=%v and (%d,%d)=%v",
					x, y, a, w-1-x, y, b)
			}
		}
	}
}

// checkUnion asserts that scanlines cover no pixel twice and that coverage
// (including alpha) is symmetric about the vertical axis.
func checkUnion(t *testing.T, lines []Scanline, w, h int) {
	t.Helper()
	cover := make(map[[2]int]uint32)
	for _, line := range lines {
		if line.Y < 0 || line.Y >= h {
			t.Fatalf("scanline out of bounds: %+v", line)
		}
		if line.X1 < 0 || line.X2 >= w || line.X1 > line.X2 {
			t.Fatalf("scanline x-range out of bounds: %+v", line)
		}
		for x := line.X1; x <= line.X2; x++ {
			k := [2]int{x, line.Y}
			if _, ok := cover[k]; ok {
				t.Fatalf("pixel %v covered twice", k)
			}
			cover[k] = line.Alpha
		}
	}
	for k, a := range cover {
		m := [2]int{w - 1 - k[0], k[1]}
		ma, ok := cover[m]
		if !ok {
			t.Fatalf("pixel %v covered but mirror %v is not", k, m)
		}
		if ma != a {
			t.Fatalf("pixel %v alpha %d but mirror %v alpha %d", k, a, m, ma)
		}
	}
}

func TestMirroredRectangleCenterOddWidth(t *testing.T) {
	// 5x3 canvas, rectangle straddling the center column
	worker := NewWorker(makeTarget(5, 3))
	rect := &Rectangle{worker, 1, 0, 3, 2}
	lines := NewMirroredShape(rect, 5).Rasterize()
	checkUnion(t, lines, 5, 3)
	// the mirror of [1,3] about x=2 is [1,3]: union must be exactly one
	// span per row, covering columns 1..3
	if len(lines) != 3 {
		t.Fatalf("expected 3 scanlines, got %d: %v", len(lines), lines)
	}
	for _, line := range lines {
		if line.X1 != 1 || line.X2 != 3 {
			t.Fatalf("expected span [1,3], got %+v", line)
		}
	}
}

func TestMirroredRectangleCenterEvenWidth(t *testing.T) {
	// 6x3 canvas, rectangle straddling the axis between columns 2 and 3
	worker := NewWorker(makeTarget(6, 3))
	rect := &Rectangle{worker, 2, 0, 3, 2}
	lines := NewMirroredShape(rect, 6).Rasterize()
	checkUnion(t, lines, 6, 3)
	if len(lines) != 3 {
		t.Fatalf("expected 3 scanlines, got %d: %v", len(lines), lines)
	}
	for _, line := range lines {
		if line.X1 != 2 || line.X2 != 3 {
			t.Fatalf("expected span [2,3], got %+v", line)
		}
	}
}

func TestMirroredRectangleDisjoint(t *testing.T) {
	// shape fully on one side: reflection lands on the other side
	for _, w := range []int{5, 6} {
		worker := NewWorker(makeTarget(w, 3))
		rect := &Rectangle{worker, 0, 0, 1, 2}
		lines := NewMirroredShape(rect, w).Rasterize()
		checkUnion(t, lines, w, 3)
		if len(lines) != 6 {
			t.Fatalf("w=%d: expected 6 scanlines, got %d: %v", w, len(lines), lines)
		}
	}
}

func TestMirroredRasterizeAllShapes(t *testing.T) {
	types := []ShapeType{
		ShapeTypeTriangle, ShapeTypeRectangle, ShapeTypeEllipse,
		ShapeTypeCircle, ShapeTypeRotatedRectangle, ShapeTypeQuadratic,
		ShapeTypeRotatedEllipse, ShapeTypePolygon,
	}
	for _, w := range []int{5, 6} {
		for _, st := range types {
			worker := NewWorker(makeTarget(w, 3))
			worker.Mirror = true
			worker.Rnd = rand.New(rand.NewSource(int64(w*100 + int(st))))
			for i := 0; i < 200; i++ {
				state := worker.RandomState(st, 128)
				shape, ok := state.Shape.(*MirroredShape)
				if !ok {
					t.Fatalf("w=%d type=%d: expected *MirroredShape, got %T",
						w, st, state.Shape)
				}
				// mutate a few times to reach out-of-bounds and
				// axis-crossing configurations
				for j := 0; j < 5; j++ {
					shape.Mutate()
					lines := shape.Rasterize()
					checkUnion(t, lines, w, 3)
				}
			}
		}
	}
}

func TestMirroredModelSteps(t *testing.T) {
	for _, w := range []int{5, 6} {
		model := newTestModel(w, 3, true, 42)
		previous := model.Score
		for i := 0; i < 5; i++ {
			model.Step(ShapeTypeTriangle, 128, 0)
			checkCurrentSymmetry(t, model.Current)
			full := differenceFull(model.Target, model.Current)
			if math.Abs(full-model.Score) > 1e-6 {
				t.Fatalf("w=%d step %d: score %v != full difference %v",
					w, i, model.Score, full)
			}
			if model.Score >= previous {
				t.Fatalf("w=%d step %d: score did not decrease: %v -> %v",
					w, i, previous, model.Score)
			}
			previous = model.Score
		}
	}
}

func TestMirroredModelDeterministic(t *testing.T) {
	for _, w := range []int{5, 6} {
		a := newTestModel(w, 3, true, 7)
		b := newTestModel(w, 3, true, 7)
		for i := 0; i < 3; i++ {
			a.Step(ShapeTypeEllipse, 128, 0)
			b.Step(ShapeTypeEllipse, 128, 0)
		}
		if a.Score != b.Score {
			t.Fatalf("w=%d: non-deterministic scores %v != %v", w, a.Score, b.Score)
		}
	}
}

func TestMirroredAddScoreConsistent(t *testing.T) {
	// a single committed pair: step score must match the resulting image
	for _, w := range []int{5, 6} {
		model := newTestModel(w, 3, true, 1)
		worker := model.Workers[0]
		worker.Mirror = true
		rect := &Rectangle{worker, 0, 0, w - 1, 2} // full-width, self-mirroring
		shape := NewMirroredShape(rect, w)
		lines := shape.Rasterize()
		checkUnion(t, lines, w, 3)
		model.Add(shape, 128)
		checkCurrentSymmetry(t, model.Current)
		full := differenceFull(model.Target, model.Current)
		if math.Abs(full-model.Score) > 1e-6 {
			t.Fatalf("w=%d: score %v != full difference %v", w, model.Score, full)
		}
	}
}

func TestMirroredSVG(t *testing.T) {
	worker := NewWorker(makeTarget(5, 3))
	rect := &Rectangle{worker, 1, 0, 2, 2}
	svg := NewMirroredShape(rect, 5).SVG("fill=\"#000000\"")
	if strings.Count(svg, "<rect") != 2 {
		t.Fatalf("expected two rect elements, got: %s", svg)
	}
	if !strings.Contains(svg, "translate(4 0) scale(-1 1)") {
		t.Fatalf("expected mirror transform, got: %s", svg)
	}
	// base shape SVG output must be unchanged
	base := rect.SVG("fill=\"#000000\"")
	if strings.Contains(base, "scale(-1 1)") {
		t.Fatalf("base SVG unexpectedly mirrored: %s", base)
	}
}

func TestMirrorDisabledByDefault(t *testing.T) {
	worker := NewWorker(makeTarget(5, 3))
	if worker.Mirror {
		t.Fatal("worker.Mirror should default to false")
	}
	state := worker.RandomState(ShapeTypeRectangle, 128)
	if _, ok := state.Shape.(*Rectangle); !ok {
		t.Fatalf("expected *Rectangle, got %T", state.Shape)
	}
	model := newTestModel(5, 3, false, 3)
	if model.Mirror {
		t.Fatal("model.Mirror should be false here")
	}
}

func TestTargetImageNotModified(t *testing.T) {
	target := makeTarget(6, 3)
	before := make([]byte, len(target.Pix))
	copy(before, target.Pix)
	model := NewModel(target, MakeHexColor("808080"), 64, 1)
	model.Mirror = true
	model.Workers[0].Rnd = rand.New(rand.NewSource(5))
	for i := 0; i < 3; i++ {
		model.Step(ShapeTypeTriangle, 128, 0)
	}
	for i := range before {
		if before[i] != target.Pix[i] {
			t.Fatalf("target image modified at byte %d", i)
		}
	}
}
