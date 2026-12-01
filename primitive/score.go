package primitive

import (
	"image"
	"math"
)

// ScoreMode selects the objective function used to score every candidate
// shape, every incremental change, the best-color estimate and the final
// score committed to the model. All four call sites share one Scorer, so the
// same definition is applied everywhere.
type ScoreMode int

const (
	// ScoreModeRGB reproduces the original primitive objective exactly:
	// RMS of the squared 8-bit channel differences (R, G, B and A),
	// normalized by 255. Selecting it keeps all outputs byte-identical to
	// the historical behavior.
	ScoreModeRGB ScoreMode = iota
	// ScoreModeLab evaluates candidates with the CIE 1976 perceptual color
	// difference Delta E*ab in CIE L*a*b* (sRGB input, D65 reference white,
	// fixed conversion constants). The reported score is the RMS of DeltaE
	// over the image pixels. The definition is fully deterministic and does
	// not depend on goroutine scheduling, worker count or image tiling.
	ScoreModeLab
)

// ParseScoreMode parses the command line spelling of a score mode.
func ParseScoreMode(s string) (ScoreMode, bool) {
	switch s {
	case "", "rgb", "RGB":
		return ScoreModeRGB, true
	case "lab", "Lab", "LAB":
		return ScoreModeLab, true
	default:
		return ScoreModeRGB, false
	}
}

// String names a score mode for log messages.
func (m ScoreMode) String() string {
	switch m {
	case ScoreModeLab:
		return "lab"
	default:
		return "rgb"
	}
}

// Scorer is the single objective-function interface used by the whole
// optimization pipeline. Full, Partial, BestColor and the model's committed
// score all go through the same implementation. The target image is passed
// explicitly so scorers stay free of package-global state.
type Scorer interface {
	// Mode reports the selected score mode.
	Mode() ScoreMode
	// Full recomputes the score of current against the target from scratch.
	Full(target, current *image.RGBA) float64
	// Partial updates the score of before for the pixels covered by lines,
	// which in after hold the newly drawn shape.
	Partial(target, before, after *image.RGBA, score float64, lines []Scanline) float64
	// BestColor estimates the color to draw over lines on current so that
	// the objective is minimized.
	BestColor(target, current *image.RGBA, lines []Scanline, alpha int) Color
}

// NewScorer builds the objective function for a target image. In Lab mode the
// target is flattened once over backdrop, which must be an opaque color; the
// flattened target is cached so candidate evaluation only converts the
// mutable candidate pixels.
func NewScorer(mode ScoreMode, target *image.RGBA, backdrop Color) Scorer {
	if mode == ScoreModeLab {
		return newLabScorer(target, backdrop)
	}
	return rgbScorer{}
}

// ---------------------------------------------------------------------------
// RGB mode: thin wrappers around the untouched historical integer code paths
// ---------------------------------------------------------------------------

type rgbScorer struct{}

func (rgbScorer) Mode() ScoreMode { return ScoreModeRGB }

func (rgbScorer) Full(target, current *image.RGBA) float64 {
	return differenceFull(target, current)
}

func (rgbScorer) Partial(target, before, after *image.RGBA, score float64, lines []Scanline) float64 {
	return differencePartial(target, before, after, score, lines)
}

func (rgbScorer) BestColor(target, current *image.RGBA, lines []Scanline, alpha int) Color {
	return computeColor(target, current, lines, alpha)
}

// ---------------------------------------------------------------------------
// Lab mode: sRGB -> CIE L*a*b*, CIE76 Delta E
// ---------------------------------------------------------------------------

// sRGB D65 XYZ matrix and reference white (fixed, reviewable constants).
const (
	d65Xn      = 0.95047
	d65Yn      = 1.0
	d65Zn      = 1.08883
	labEpsilon = (6.0 / 29.0) * (6.0 / 29.0) * (6.0 / 29.0) // (6/29)^3
	labKappa   = (29.0 / 3.0) * (29.0 / 3.0)                // (29/3)^2
)

// srgbLinear8 caches the linearized sRGB value of each 8-bit channel, so the
// hot loop never calls math.Pow.
var srgbLinear8 [256]float64

func init() {
	for i := 0; i < 256; i++ {
		c := float64(i) / 255.0
		if c <= 0.04045 {
			srgbLinear8[i] = c / 12.92
		} else {
			srgbLinear8[i] = math.Pow((c+0.055)/1.055, 2.4)
		}
	}
}

// labF is the CIE L*a*b* nonlinearity f(t).
func labF(t float64) float64 {
	if t > labEpsilon {
		return math.Cbrt(t)
	}
	return t/(3*labKappa) + 4.0/29.0
}

// labFromLinear converts linear-light sRGB (0..1) to CIE L*a*b* under D65.
func labFromLinear(r, g, b float64) (l, a, bb float64) {
	x := r*0.4124564 + g*0.3575761 + b*0.1804375
	y := r*0.2126729 + g*0.7151522 + b*0.0721750
	z := r*0.0193339 + g*0.1191920 + b*0.9503041
	fx := labF(x / d65Xn)
	fy := labF(y / d65Yn)
	fz := labF(z / d65Zn)
	return 116*fy - 16, 500 * (fx - fy), 200 * (fy - fz)
}

// labFrom8 converts an 8-bit sRGB pixel to CIE L*a*b* using the exact fixed
// formula. It is the reference conversion used by the hand-calculated tests.
func labFrom8(r, g, b uint8) (float64, float64, float64) {
	return labFromLinear(srgbLinear8[r], srgbLinear8[g], srgbLinear8[b])
}

// deltaESq returns the squared CIE76 color difference between two Lab colors.
func deltaESq(l1, a1, b1, l2, a2, b2 float64) float64 {
	dl := l1 - l2
	da := a1 - a2
	db := b1 - b2
	return dl*dl + da*da + db*db
}

// compositeByte mirrors one channel of drawLines exactly, including its
// 16-bit integer arithmetic. Sharing this function guarantees that the color
// a candidate is scored with is the color that would actually be painted.
//
//	im = uint8((dst*a + src*ma) / 0xffff >> 8),
//	a  = (0xffff - sa*ma/0xffff) * 0x101, src = src8*0x101
func compositeByte(dst, src8 uint8, sa, ma uint32) uint8 {
	const m = 0xffff
	src := uint32(src8) * 0x101
	a := (m - sa*ma/m) * 0x101
	return uint8(((uint32(dst)*a + src*ma) / m) >> 8)
}

// flattenPixel composites a possibly (semi-)transparent target pixel over the
// opaque backdrop using the same source-over integer arithmetic as the
// renderer. Fully transparent target pixels therefore reduce to the backdrop
// color and carry zero error wherever the current image equals the backdrop.
func flattenPixel(tr, tg, tb, ta uint8, bd Color) (uint8, uint8, uint8) {
	sa := uint32(ta) * 0x101
	r := compositeByte(uint8(bd.R), tr, sa, 0xffff)
	g := compositeByte(uint8(bd.G), tg, sa, 0xffff)
	b := compositeByte(uint8(bd.B), tb, sa, 0xffff)
	return r, g, b
}

// labCacheBits sizes the per-scorer direct-mapped Lab memo table. Each worker
// owns a private scorer (see NewWorkerWithScorer), so the cache needs no
// locking; a miss recomputes the exact deterministic value, therefore the
// cache can never change a score, only its cost.
const labCacheBits = 16

type labScorer struct {
	w, h      int
	backdrop  Color
	targetLab []float64 // 3 floats per pixel, row-major, target flattened over backdrop
	// Goroutine-local memoization of the exact Lab formula.
	cacheKey [1 << labCacheBits]uint32
	cacheL   [1 << labCacheBits]float64
	cacheA   [1 << labCacheBits]float64
	cacheB   [1 << labCacheBits]float64
	// Persistent composite tables keyed by (source alpha, coverage mask).
	// Retained across BestColor calls so the 64 KB tables are built once per
	// distinct pair instead of once per candidate; the scorer is
	// single-goroutine, so the map needs no synchronization.
	compTables map[compTableKey]*compTable
}

type compTableKey struct {
	sa, ma uint32
}

func newLabScorer(target *image.RGBA, backdrop Color) *labScorer {
	w := target.Bounds().Dx()
	h := target.Bounds().Dy()
	s := &labScorer{
		w:          w,
		h:          h,
		backdrop:   backdrop,
		targetLab:  make([]float64, w*h*3),
		compTables: map[compTableKey]*compTable{},
	}
	i := 0
	for y := 0; y < h; y++ {
		off := target.PixOffset(0, y)
		for x := 0; x < w; x++ {
			r, g, b := flattenPixel(
				target.Pix[off], target.Pix[off+1], target.Pix[off+2], target.Pix[off+3], backdrop)
			l, a, bb := labFrom8(r, g, b)
			s.targetLab[i] = l
			s.targetLab[i+1] = a
			s.targetLab[i+2] = bb
			i += 3
			off += 4
		}
	}
	return s
}

func (s *labScorer) Mode() ScoreMode { return ScoreModeLab }

// labAt returns the exact Lab value of an 8-bit sRGB triple through the
// scorer's private direct-mapped memo table. Stored keys are offset by one so
// the zero value of the key array means "empty".
func (s *labScorer) labAt(r, g, b uint8) (float64, float64, float64) {
	key := uint32(r)<<16 | uint32(g)<<8 | uint32(b)
	idx := key & (1<<labCacheBits - 1)
	if s.cacheKey[idx] == key+1 {
		return s.cacheL[idx], s.cacheA[idx], s.cacheB[idx]
	}
	l, a, bb := labFrom8(r, g, b)
	s.cacheKey[idx] = key + 1
	s.cacheL[idx] = l
	s.cacheA[idx] = a
	s.cacheB[idx] = bb
	return l, a, bb
}

// pixelDeltaESq scores one covered pixel: it reconstructs the painted color
// with the renderer's exact integer compositing, converts it to Lab and
// returns DeltaE76^2 against the flattened target Lab value.
func (s *labScorer) pixelDeltaESq(im *image.RGBA, off int, r, g, b uint8, sa, ma uint32) float64 {
	pr := compositeByte(im.Pix[off], r, sa, ma)
	pg := compositeByte(im.Pix[off+1], g, sa, ma)
	pb := compositeByte(im.Pix[off+2], b, sa, ma)
	l, a, bb := s.labAt(pr, pg, pb)
	k := (off / 4) * 3
	return deltaESq(l, a, bb, s.targetLab[k], s.targetLab[k+1], s.targetLab[k+2])
}

func (s *labScorer) Full(target, current *image.RGBA) float64 {
	n := s.w * s.h
	var total float64
	i := 0
	for y := 0; y < s.h; y++ {
		off := current.PixOffset(0, y)
		for x := 0; x < s.w; x++ {
			l, a, b := s.labAt(current.Pix[off], current.Pix[off+1], current.Pix[off+2])
			total += deltaESq(l, a, b, s.targetLab[i], s.targetLab[i+1], s.targetLab[i+2])
			i += 3
			off += 4
		}
	}
	return math.Sqrt(total / float64(n))
}

func (s *labScorer) Partial(target, before, after *image.RGBA, score float64, lines []Scanline) float64 {
	n := float64(s.w * s.h)
	// Reconstruct the running sum of squared errors from the public score so
	// the function needs no extra mutable state; this mirrors the RGB
	// bookkeeping exactly and makes Partial(score=Full(...)) == Full(...).
	total := score * score * n
	for _, line := range lines {
		i := before.PixOffset(line.X1, line.Y)
		for x := line.X1; x <= line.X2; x++ {
			k := (i / 4) * 3
			l1, a1, b1 := s.labAt(before.Pix[i], before.Pix[i+1], before.Pix[i+2])
			l2, a2, b2 := s.labAt(after.Pix[i], after.Pix[i+1], after.Pix[i+2])
			total -= deltaESq(l1, a1, b1, s.targetLab[k], s.targetLab[k+1], s.targetLab[k+2])
			total += deltaESq(l2, a2, b2, s.targetLab[k], s.targetLab[k+1], s.targetLab[k+2])
			i += 4
		}
	}
	return math.Sqrt(total / n)
}

// compTable memoizes compositeByte for one (sa, ma) pair: out[dst][src].
// Integer-only and built lazily; values are exact renderer arithmetic.
type compTable struct {
	sa, ma uint32
	out    [256][256]uint8
}

func newCompTable(sa, ma uint32) *compTable {
	t := &compTable{sa: sa, ma: ma}
	for dst := 0; dst < 256; dst++ {
		for src := 0; src < 256; src++ {
			t.out[dst][src] = compositeByte(uint8(dst), uint8(src), sa, ma)
		}
	}
	return t
}

// BestColor minimizes DeltaE over the covered pixels. The covered pixels in
// Lab are coupled through the integer source-over compositing, so unlike RGB
// there is no closed-form channel average; instead a deterministic coordinate
// descent starts from the RGB-mode least-squares color (the historical
// estimate) and walks each 8-bit channel toward the same objective used by
// Full/Partial. Alpha is held fixed, matching the RGB-mode convention.
//
// The composite lookup table and the Lab memo are private to this worker's
// scorer, so repeated calls and parallel workers produce identical results.
func (s *labScorer) BestColor(target, current *image.RGBA, lines []Scanline, alpha int) Color {
	if len(lines) == 0 {
		return Color{}
	}
	// Warm start from the RGB-mode estimate computed by the unchanged
	// computeColor path; it only seeds the search, the objective below is
	// the same DeltaE used everywhere else.
	start := computeColor(target, current, lines, alpha)
	best := Color{start.R, start.G, start.B, alpha}
	sa := uint32(alpha) * 0x101

	// Reuse exact composite tables across candidates and calls via the
	// scorer's persistent map. Filled shapes almost always use just
	// ma=0xffff; antialiased edges add a few more distinct masks.
	tableFor := func(ma uint32) *compTable {
		key := compTableKey{sa, ma}
		if t, ok := s.compTables[key]; ok {
			return t
		}
		t := newCompTable(sa, ma)
		s.compTables[key] = t
		return t
	}

	// Sum in fixed scanline order -- the same traversal Partial uses -- so
	// the floating-point result is deterministic and independent of worker
	// count or scheduling.
	energy := func(c Color) float64 {
		var total float64
		for _, line := range lines {
			t := tableFor(line.Alpha)
			i := current.PixOffset(line.X1, line.Y)
			for x := line.X1; x <= line.X2; x++ {
				pr := t.out[current.Pix[i]][c.R]
				pg := t.out[current.Pix[i+1]][c.G]
				pb := t.out[current.Pix[i+2]][c.B]
				l, a, bb := s.labAt(pr, pg, pb)
				k := (i / 4) * 3
				total += deltaESq(l, a, bb, s.targetLab[k], s.targetLab[k+1], s.targetLab[k+2])
				i += 4
			}
		}
		return total
	}
	bestE := energy(best)
	// Deterministic coordinate descent with shrinking step sizes. For each
	// step in [32,16,8,4,2,1] the three channels are probed in both
	// directions and only strict improvements are accepted; whenever a move
	// is accepted the current step is re-swept until it stops improving,
	// then the search narrows to the next smaller step. It never uses the
	// RNG (identical candidates always get identical colors).
	for _, step := range []int{32, 16, 8, 4, 2, 1} {
		improved := true
		for improved {
			improved = false
			channels := [3]int{best.R, best.G, best.B}
			for ch := 0; ch < 3; ch++ {
				for _, dir := range []int{-1, 1} {
					v := clampInt(channels[ch]+dir*step, 0, 255)
					if v == channels[ch] {
						continue
					}
					cand := best
					switch ch {
					case 0:
						cand.R = v
					case 1:
						cand.G = v
					case 2:
						cand.B = v
					}
					if e := energy(cand); e < bestE {
						bestE = e
						best = cand
						channels = [3]int{best.R, best.G, best.B}
						improved = true
					}
				}
			}
		}
	}
	return best
}
