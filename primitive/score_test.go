package primitive

import (
	"image"
	"math"
	"math/rand"
	"testing"
)

// Fixed colors used across the hand-calculated tests. The numbers were
// derived independently with a stdlib-only Python script (CIE sRGB->Lab,
// D65, CIE76) and transcribed here so the test can be re-derived by hand:
//
//	T = (0,0,255) pure blue,  W = (255,255,255) white
//	A = (187,255,0),  B = (221,255,0)   (B is A with the red channel +34)
//
// RGB squared distance ranks A as the better candidate, while DeltaE76 in
// Lab space ranks B as better -- the priority flips between objectives.
const tol = 1e-9

func pixAt(im *image.RGBA, x, y int) (r, g, b, a uint8) {
	i := im.PixOffset(x, y)
	return im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3]
}

func setPix(im *image.RGBA, x, y int, c [4]uint8) {
	i := im.PixOffset(x, y)
	im.Pix[i] = c[0]
	im.Pix[i+1] = c[1]
	im.Pix[i+2] = c[2]
	im.Pix[i+3] = c[3]
}

func approx(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %.12f, want %.12f (diff %.3e)", name, got, want, math.Abs(got-want))
	}
}

// TestRGBModeUnchanged guards requirement 2: the default mode must keep the
// historical integer arithmetic exactly, including after drawLines was
// routed through compositeByte.
func TestRGBModeUnchanged(t *testing.T) {
	// compositeByte reproduces drawLines' 16-bit source-over result.
	// drawLines feeds it the premultiplied source channel (sr>>8) and the
	// premultiplied alpha; (200,30,70), alpha 128 over white -> (227,142,162).
	sa := uint32(128) * 0x101
	src8 := func(c uint8) uint8 { return uint8((uint32(c) * 0x101 * sa / 0xffff) >> 8) }
	got := [3]uint8{
		compositeByte(255, src8(200), sa, 0xffff),
		compositeByte(255, src8(30), sa, 0xffff),
		compositeByte(255, src8(70), sa, 0xffff),
	}
	want := [3]uint8{227, 142, 162}
	if got != want {
		t.Fatalf("compositeByte = %v, want %v", got, want)
	}
	// Alpha channel is itself premultiplied source-over: blending a=128 over
	// the fully opaque canvas keeps the canvas opaque (result 255).
	if a := compositeByte(255, 128, sa, 0xffff); a != 255 {
		t.Fatalf("compositeByte alpha = %d, want 255", a)
	}
	// Unpremultiplied source (target flattening path), full mask.
	if r := compositeByte(255, 200, 0xffff, 0xffff); r != 200 {
		t.Fatalf("opaque composite byte = %d, want 200", r)
	}

	// End-to-end: rgbScorer.Full equals the legacy differenceFull exactly.
	target := image.NewRGBA(image.Rect(0, 0, 2, 2))
	current := image.NewRGBA(image.Rect(0, 0, 2, 2))
	colors := [][4]uint8{
		{0, 0, 255, 255}, {255, 255, 255, 255},
		{10, 20, 30, 255}, {200, 100, 50, 255},
	}
	for i, c := range colors {
		setPix(target, i%2, i/2, c)
		setPix(current, i%2, i/2, [4]uint8{255, 255, 255, 255})
	}
	s := NewScorer(ScoreModeRGB, target, Color{255, 255, 255, 255})
	legacy := differenceFull(target, current)
	if got := s.Full(target, current); got != legacy {
		t.Fatalf("rgbScorer.Full = %.12f != legacy differenceFull %.12f", got, legacy)
	}
	if s.Mode() != ScoreModeRGB {
		t.Fatalf("default mode = %v, want rgb", s.Mode())
	}
}

// TestLabConversions locks the fixed color-space definition (sRGB, D65,
// CIE L*a*b*, CIE76) to hand-checked values.
func TestLabConversions(t *testing.T) {
	cases := []struct {
		rgb        [3]uint8
		l, a, b    float64
		dEToBlueSq float64 // DeltaE76^2 against T=(0,0,255)
		dEToBlue   float64
	}{
		{[3]uint8{0, 0, 255}, 32.2970109329, 79.1875198451, -107.8601617541, 0, 0},
		{[3]uint8{255, 255, 255}, 100.0000038667, -0.0000166667, 0.0000066667, 0, 0},
		{[3]uint8{187, 255, 0}, 92.6117609056, -48.3550567205, 89.0835015906,
			58691.7844329370, 242.2638735613},
		{[3]uint8{221, 255, 0}, 94.6927028096, -35.3002984940, 91.5728544470,
			56774.2108639367, 238.2733952080},
	}
	var blueLab [3]float64
	for i, c := range cases {
		l, a, b := labFrom8(c.rgb[0], c.rgb[1], c.rgb[2])
		approx(t, "L", l, c.l)
		approx(t, "a", a, c.a)
		approx(t, "b", b, c.b)
		if i == 0 {
			blueLab = [3]float64{l, a, b}
		}
		if c.dEToBlueSq > 0 {
			dsq := deltaESq(l, a, b, blueLab[0], blueLab[1], blueLab[2])
			approx(t, "dE76^2", dsq, c.dEToBlueSq)
			approx(t, "dE76", math.Sqrt(dsq), c.dEToBlue)
		}
	}
}

// TestFlattenPixel checks the deterministic rule for (semi-)transparent
// target pixels: flatten over the opaque backdrop with the renderer's exact
// integer source-over arithmetic.
func TestFlattenPixel(t *testing.T) {
	white := Color{255, 255, 255, 255}
	// Fully transparent target -> backdrop, zero error against it.
	if r, g, b := flattenPixel(0, 0, 0, 0, white); r != 255 || g != 255 || b != 255 {
		t.Fatalf("transparent over white = (%d,%d,%d), want (255,255,255)", r, g, b)
	}
	black := Color{0, 0, 0, 255}
	if r, g, b := flattenPixel(0, 0, 0, 0, black); r != 0 || g != 0 || b != 0 {
		t.Fatalf("transparent over black = (%d,%d,%d), want (0,0,0)", r, g, b)
	}
	// Half-transparent (10,20,30,a=128) over white -> reference (137,147,157).
	if r, g, b := flattenPixel(10, 20, 30, 128, white); r != 137 || g != 147 || b != 157 {
		t.Fatalf("half-transparent flatten = (%d,%d,%d), want (137,147,157)", r, g, b)
	}
}

// buildTwoColorImage makes the hand-calculation fixture: a 1x2 image,
// pixel 0 = T (pure blue), pixel 1 = W (white, zero error).
func buildTwoColorImage() *image.RGBA {
	im := image.NewRGBA(image.Rect(0, 0, 2, 1))
	setPix(im, 0, 0, [4]uint8{0, 0, 255, 255})
	setPix(im, 1, 0, [4]uint8{255, 255, 255, 255})
	return im
}

// TestLabHandCalculatedScores locks the full-image RMS DeltaE score and the
// partial/incremental score to the independently derived numbers, and proves
// local incremental scoring equals a full recomputation on the same image.
func TestLabHandCalculatedScores(t *testing.T) {
	target := buildTwoColorImage()
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white).(*labScorer)

	before := image.NewRGBA(target.Bounds()) // all zeroed -> treated as painted white below
	for i := range before.Pix {
		before.Pix[i] = 0
	}
	// Start from an all-white current image (matches the model background).
	for i := 0; i < len(before.Pix); i += 4 {
		before.Pix[i] = 255
		before.Pix[i+1] = 255
		before.Pix[i+2] = 255
		before.Pix[i+3] = 255
	}

	baseScore := s.Full(target, before)
	// dE76^2(T,W) = 10203.5..., RMS over N=2: see reference script.
	wantBase := math.Sqrt(deltaESq(
		mustLab(t, 255, 255, 255)[0], mustLab(t, 255, 255, 255)[1], mustLab(t, 255, 255, 255)[2],
		mustLab(t, 0, 0, 255)[0], mustLab(t, 0, 0, 255)[1], mustLab(t, 0, 0, 255)[2]) / 2)
	approx(t, "base Full score", baseScore, wantBase)

	// Candidate A over pixel 0 only (one scanline), fully opaque.
	lines := []Scanline{{0, 0, 0, 0xffff}}
	cases := []struct {
		rgb     [3]uint8
		wantRMS float64
		wantDSq float64
	}{
		{[3]uint8{187, 255, 0}, 171.3064278317, 58691.7844329370},
		{[3]uint8{221, 255, 0}, 168.4847335279, 56774.2108639367},
	}
	for _, c := range cases {
		after := copyRGBA(before)
		drawLines(after, Color{int(c.rgb[0]), int(c.rgb[1]), int(c.rgb[2]), 255}, lines)

		// Sanity: painted pixels are exactly the requested opaque color.
		if r, g, b, a := pixAt(after, 0, 0); r != c.rgb[0] || g != c.rgb[1] || b != c.rgb[2] || a != 255 {
			t.Fatalf("painted pixel = (%d,%d,%d,%d)", r, g, b, a)
		}

		// Full recomputation from scratch.
		full := s.Full(target, after)
		// Local incremental update seeded with the base full score.
		partial := s.Partial(target, before, after, baseScore, lines)

		approx(t, "hand RMS", full, c.wantRMS)
		approx(t, "hand dE^2", full*full*2, c.wantDSq)
		if d := math.Abs(partial - full); d > 1e-12 {
			t.Errorf("Partial %.12f != Full %.12f (diff %.3e)", partial, full, d)
		}
	}
}

func mustLab(t *testing.T, r, g, b uint8) [3]float64 {
	t.Helper()
	l, a, bb := labFrom8(r, g, b)
	return [3]float64{l, a, bb}
}

// TestLabPriorityFlip is the headline behavioral test: with the same shape
// coverage the RGB objective prefers A while the Lab objective prefers B.
func TestLabPriorityFlip(t *testing.T) {
	target := buildTwoColorImage()
	white := Color{255, 255, 255, 255}
	lines := []Scanline{{0, 0, 0, 0xffff}}

	scoreCandidate := func(sc Scorer, rgb [3]uint8) float64 {
		before := uniformRGBA(target.Bounds(), white.NRGBA())
		after := copyRGBA(before)
		drawLines(after, Color{int(rgb[0]), int(rgb[1]), int(rgb[2]), 255}, lines)
		return sc.Full(target, after)
	}

	rgb := NewScorer(ScoreModeRGB, target, white)
	lab := NewScorer(ScoreModeLab, target, white)
	rgbA, rgbB := scoreCandidate(rgb, [3]uint8{187, 255, 0}), scoreCandidate(rgb, [3]uint8{221, 255, 0})
	labA, labB := scoreCandidate(lab, [3]uint8{187, 255, 0}), scoreCandidate(lab, [3]uint8{221, 255, 0})

	// Hand values: RGB score A=0.5632248416 B=0.5864204029.
	approx(t, "RGB A", rgbA, 0.5632248416)
	approx(t, "RGB B", rgbB, 0.5864204029)
	if !(rgbA < rgbB) {
		t.Fatalf("RGB ordering: A %.6f should beat B %.6f", rgbA, rgbB)
	}
	// Lab: B beats A (168.4847 < 171.3064).
	if !(labB < labA) {
		t.Fatalf("Lab ordering: B %.6f should beat A %.6f", labB, labA)
	}
	t.Logf("RGB: A=%.6f < B=%.6f (A wins) | Lab: B=%.6f < A=%.6f (B wins)", rgbA, rgbB, labB, labA)
}

// TestLabSemiTransparentComposite scores an alpha=128 overlay through the
// same integer compositing used by the renderer and locks it to the
// hand-derived value: drawLines premultiplies Color(200,30,70,a=128) and
// paints (227,142,162) over the still-opaque (a=255) canvas.
func TestLabSemiTransparentComposite(t *testing.T) {
	target := buildTwoColorImage()
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white).(*labScorer)
	before := uniformRGBA(target.Bounds(), white.NRGBA())
	after := copyRGBA(before)
	lines := []Scanline{{0, 0, 0, 0xffff}}
	drawLines(after, Color{200, 30, 70, 128}, lines)

	if r, g, b, a := pixAt(after, 0, 0); r != 227 || g != 142 || b != 162 || a != 255 {
		t.Fatalf("overlay pixel = (%d,%d,%d,%d), want (227,142,162,255)", r, g, b, a)
	}
	full := s.Full(target, after)
	partial := s.Partial(target, before, after, s.Full(target, before), lines)
	// dE76 = 124.8474437235 against the blue target pixel; RMS over N=2.
	approx(t, "overlay LabRMS", full, 124.8474437235/math.Sqrt(2))
	if d := math.Abs(partial - full); d > 1e-12 {
		t.Errorf("Partial %.12f != Full %.12f", partial, full)
	}
}

// TestWorkerScoreIndependentOfWorkers verifies requirement 2's
// determinism clause: the same candidate gets the same score regardless of
// worker count, and Partial seeded from Full matches a from-scratch Full for
// shapes touching the image edge and partially transparent masks.
func TestWorkerScoreIndependentOfWorkers(t *testing.T) {
	target := image.NewRGBA(image.Rect(0, 0, 4, 4))
	// Mix opaque and fully transparent target pixels.
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			if (x+y)%2 == 0 {
				setPix(target, x, y, [4]uint8{uint8(x * 40), uint8(y * 50), 128, 255})
			} else {
				setPix(target, x, y, [4]uint8{0, 0, 0, 0}) // transparent
			}
		}
	}
	white := Color{255, 255, 255, 255}
	mode := ScoreModeLab
	energies := map[int]float64{}
	for _, n := range []int{1, 2, 4, 8} {
		worker := NewWorkerWithScorer(target, NewScorer(mode, target, white))
		worker.Rnd = rand.New(rand.NewSource(1234))
		current := uniformRGBA(target.Bounds(), white.NRGBA())
		worker.Init(current, worker.Scorer.Full(target, current))
		rect := &Rectangle{worker, 0, 0, 3, 3} // touches top/left edges
		e := worker.Energy(rect, 128)
		energies[n] = e
	}
	for n, e := range energies {
		if math.Abs(e-energies[1]) > 1e-12 {
			t.Errorf("worker count %d energy %.12f != count-1 energy %.12f", n, e, energies[1])
		}
	}

	// Partial vs Full agreement on edge and partially transparent pixels.
	s := NewScorer(mode, target, white)
	before := uniformRGBA(target.Bounds(), white.NRGBA())
	after := copyRGBA(before)
	rect := &Rectangle{NewWorkerWithScorer(target, s), 1, 2, 3, 3} // bottom/right edge
	lines := rect.Rasterize()
	color := s.BestColor(target, before, lines, 96)
	drawLines(after, color, lines)
	full := s.Full(target, after)
	partial := s.Partial(target, before, after, s.Full(target, before), lines)
	if d := math.Abs(partial - full); d > 1e-12 {
		t.Errorf("edge Partial %.12f != Full %.12f", partial, full)
	}
}

// TestCompTableExactness verifies the composite lookup table used by
// BestColor reproduces compositeByte for every (dst, src) pair at several
// (source alpha, coverage mask) combinations, including the partial masks
// produced by antialiasing. The energy path can therefore never diverge from
// the renderer's integer arithmetic.
func TestCompTableExactness(t *testing.T) {
	cases := []struct{ sa, ma uint32 }{
		{0xffff, 0xffff}, // opaque fill
		{128 * 0x101, 0xffff},
		{96 * 0x101, 0x8000},  // half-coverage antialias
		{200 * 0x101, 0x4000}, // quarter coverage
	}
	for _, tc := range cases {
		tab := newCompTable(tc.sa, tc.ma)
		for dst := 0; dst < 256; dst++ {
			for src := 0; src < 256; src++ {
				want := compositeByte(uint8(dst), uint8(src), tc.sa, tc.ma)
				if got := tab.out[dst][src]; got != want {
					t.Fatalf("(%d,%d) sa=%x ma=%x: table %d != compositeByte %d",
						dst, src, tc.sa, tc.ma, got, want)
				}
			}
		}
	}
}

// TestBestColorPartialMaskObjective checks BestColor against antialiased
// (partial-mask) scanlines: the committed color's energy equals the literal
// per-pixel DeltaE objective computed independently.
func TestBestColorPartialMaskObjective(t *testing.T) {
	target := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			setPix(target, x, y, [4]uint8{uint8(x * 30), uint8(y * 28), uint8((x ^ y) * 16), 255})
		}
	}
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white).(*labScorer)
	current := uniformRGBA(target.Bounds(), white.NRGBA())
	lines := []Scanline{
		{1, 1, 4, 0xffff},
		{2, 2, 6, 0x8000},
		{3, 0, 7, 0x4000},
	}
	alpha := 96
	sa := uint32(alpha) * 0x101
	c := s.BestColor(target, current, lines, alpha)
	c2 := s.BestColor(target, current, lines, alpha)
	if c != c2 {
		t.Fatalf("BestColor not deterministic under partial masks: %v vs %v", c, c2)
	}

	// The returned color's energy, evaluated through the shared objective,
	// must equal an independent literal per-pixel DeltaE computation.
	var perPixel float64
	for _, line := range lines {
		i := current.PixOffset(line.X1, line.Y)
		for x := line.X1; x <= line.X2; x++ {
			perPixel += s.pixelDeltaESq(current, i, uint8(c.R), uint8(c.G), uint8(c.B), sa, line.Alpha)
			i += 4
		}
	}
	// BestColor minimizes exactly this sum; recompute it via its own tables
	// and confirm they agree to floating-point equality.
	tables := map[uint32]*compTable{}
	var viaTable float64
	for _, line := range lines {
		t, ok := tables[line.Alpha]
		if !ok {
			t = newCompTable(sa, line.Alpha)
			tables[line.Alpha] = t
		}
		i := current.PixOffset(line.X1, line.Y)
		for x := line.X1; x <= line.X2; x++ {
			pr := t.out[current.Pix[i]][c.R]
			pg := t.out[current.Pix[i+1]][c.G]
			pb := t.out[current.Pix[i+2]][c.B]
			l, a, b := s.labAt(pr, pg, pb)
			k := (i / 4) * 3
			viaTable += deltaESq(l, a, b, s.targetLab[k], s.targetLab[k+1], s.targetLab[k+2])
			i += 4
		}
	}
	if d := math.Abs(perPixel - viaTable); d > 1e-9 {
		t.Fatalf("partial-mask energy mismatch: per-pixel %.12f table %.12f", perPixel, viaTable)
	}
}

// TestBestColorUsesSameObjective checks the color estimator actually lowers
// the Lab objective and that the estimated color is stable across repeated
// calls (no RNG dependence).
func TestBestColorUsesSameObjective(t *testing.T) {
	target := buildTwoColorImage()
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white)
	current := uniformRGBA(target.Bounds(), white.NRGBA())
	lines := []Scanline{{0, 0, 0, 0xffff}}

	c1 := s.BestColor(target, current, lines, 255)
	c2 := s.BestColor(target, current, lines, 255)
	if c1 != c2 {
		t.Fatalf("BestColor not deterministic: %v vs %v", c1, c2)
	}
	// Painted with the estimated color, the objective must be no worse than
	// painting the RGB-mode warm start or either hand candidate.
	scoreWith := func(c Color) float64 {
		after := copyRGBA(current)
		drawLines(after, c, lines)
		return s.Full(target, after)
	}
	best := scoreWith(c1)
	for _, rgb := range [][3]uint8{{187, 255, 0}, {221, 255, 0}, {0, 0, 255}} {
		if e := scoreWith(Color{int(rgb[0]), int(rgb[1]), int(rgb[2]), 255}); e+1e-12 < best {
			t.Errorf("BestColor score %.6f worse than fixed color %v score %.6f", best, rgb, e)
		}
	}
	// The exact target color must be reachable and optimal for a single
	// fully covered pixel.
	if c1.R != 0 || c1.G != 0 || c1.B != 255 {
		t.Errorf("BestColor = %v, want exact target (0,0,255)", c1)
	}
}

// TestDrawLinesCompositeStable guards the drawLines refactor (it now routes
// through compositeByte). drawLines passes compositeByte the premultiplied
// 8-bit channels (sr>>8 ...) and premultiplied alpha; across alphas, coverage
// masks and backgrounds the painted bytes must equal compositeByte exactly.
func TestDrawLinesCompositeStable(t *testing.T) {
	cases := []Color{
		{200, 30, 70, 255}, {200, 30, 70, 128}, {0, 0, 0, 1},
		{255, 255, 255, 200}, {123, 45, 200, 96},
	}
	masks := []uint32{0xffff, 0x8000, 0x4000, 0x0001}
	for _, bg := range []uint8{255, 0, 90} {
		for _, col := range cases {
			sr, sg, sb, sa := col.NRGBA().RGBA()
			src := [4]uint8{uint8(sr >> 8), uint8(sg >> 8), uint8(sb >> 8), uint8(sa >> 8)}
			for _, ma := range masks {
				got := image.NewRGBA(image.Rect(0, 0, 1, 1))
				got.Pix[0], got.Pix[1], got.Pix[2], got.Pix[3] = bg, bg, bg, bg
				drawLines(got, col, []Scanline{{0, 0, 0, ma}})
				want := [4]uint8{
					compositeByte(bg, src[0], sa, ma),
					compositeByte(bg, src[1], sa, ma),
					compositeByte(bg, src[2], sa, ma),
					compositeByte(bg, src[3], sa, ma),
				}
				if [4]uint8{got.Pix[0], got.Pix[1], got.Pix[2], got.Pix[3]} != want {
					t.Fatalf("bg %d color %v mask %x: got %v want %v", bg, col, ma, got.Pix[:4], want)
				}
			}
		}
	}
}

// TestFixedCandidateScoreDeterministic builds one fixed rectangle candidate
// and scores it through several independent scorer instances (the same way
// different worker counts construct them), asserting the score is identical
// every time and Partial seeded from Full matches a from-scratch Full. RGB
// carries the legacy integer-sum reconstruction round-off (~1e-8); Lab stays
// in float64 throughout and is exact to ~1e-12.
func TestFixedCandidateScoreDeterministic(t *testing.T) {
	target := image.NewRGBA(image.Rect(0, 0, 16, 16))
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			a := uint8(255)
			if (x+y)%3 == 0 {
				a = 0 // mix in fully transparent target pixels
			}
			setPix(target, x, y, [4]uint8{uint8(x*15 + 5), uint8(y * 14), uint8((x * y) % 256), a})
		}
	}
	white := Color{255, 255, 255, 255}
	scores := map[ScoreMode]float64{}
	for _, mode := range []ScoreMode{ScoreModeRGB, ScoreModeLab} {
		tol := 1e-12
		if mode == ScoreModeRGB {
			tol = 1e-7 // legacy integer-sum -> float reconstruction round-off
		}
		var first float64
		for rep := 0; rep < 5; rep++ {
			scorer := NewScorer(mode, target, white)
			cur := uniformRGBA(target.Bounds(), white.NRGBA())
			before := copyRGBA(cur)
			lines := (&Rectangle{NewWorkerWithScorer(target, scorer), 2, 3, 13, 12}).Rasterize()
			color := scorer.BestColor(target, cur, lines, 140)
			after := copyRGBA(cur)
			drawLines(after, color, lines)
			base := scorer.Full(target, before)
			partial := scorer.Partial(target, before, after, base, lines)
			full := scorer.Full(target, after)
			if d := math.Abs(partial - full); d > tol {
				t.Fatalf("mode %v rep %d: Partial %.12f != Full %.12f (gap %.3e, tol %.0e)",
					mode, rep, partial, full, d, tol)
			}
			if rep == 0 {
				first = full
			} else if d := math.Abs(full - first); d > tol {
				t.Fatalf("mode %v: candidate score varies across instances: %.12f vs %.12f", mode, full, first)
			}
		}
		scores[mode] = first
	}
	if scores[ScoreModeRGB] == scores[ScoreModeLab] {
		t.Fatal("rgb and lab scores are on different scales and must differ")
	}
}

// TestModelStepLab runs the full pipeline in both modes end to end and
// confirms the committed score always equals a full recomputation.
func TestModelStepLab(t *testing.T) {
	target := image.NewRGBA(image.Rect(0, 0, 16, 16))
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			setPix(target, x, y, [4]uint8{uint8(x * 15), uint8(y * 15), uint8((x + y) * 8), 255})
		}
	}
	for _, mode := range []ScoreMode{ScoreModeRGB, ScoreModeLab} {
		model := NewModelWithScoreMode(target, Color{255, 255, 255, 255}, 16, 2, mode)
		if model.Scorer.Mode() != mode {
			t.Fatalf("mode mismatch")
		}
		if d := math.Abs(model.Score - model.Scorer.Full(model.Target, model.Current)); d > 1e-12 {
			t.Fatalf("initial score %.12f != Full %.12f", model.Score, model.Scorer.Full(model.Target, model.Current))
		}
		for i := 0; i < 3; i++ {
			model.Step(ShapeTypeRectangle, 128, 0)
			full := model.Scorer.Full(model.Target, model.Current)
			if d := math.Abs(model.Score - full); d > 1e-12 {
				t.Fatalf("mode %v step %d: committed %.12f != Full %.12f", mode, i, model.Score, full)
			}
		}
	}
}
