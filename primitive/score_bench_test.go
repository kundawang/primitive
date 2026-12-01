package primitive

import (
	"image"
	"math/rand"
	"testing"
)

func benchTarget() *image.RGBA {
	rnd := rand.New(rand.NewSource(7))
	im := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for i := 0; i < len(im.Pix); i += 4 {
		im.Pix[i] = uint8(rnd.Intn(256))
		im.Pix[i+1] = uint8(rnd.Intn(256))
		im.Pix[i+2] = uint8(rnd.Intn(256))
		im.Pix[i+3] = 255
	}
	return im
}

func BenchmarkEnergyRGB(b *testing.B) {
	target := benchTarget()
	white := Color{255, 255, 255, 255}
	w := NewWorkerWithScorer(target, NewScorer(ScoreModeRGB, target, white))
	w.Rnd = rand.New(rand.NewSource(1))
	current := uniformRGBA(target.Bounds(), white.NRGBA())
	w.Init(current, w.Scorer.Full(target, current))
	rect := &Rectangle{w, 20, 20, 90, 90}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		w.Energy(rect, 128)
	}
}

func BenchmarkEnergyLab(b *testing.B) {
	target := benchTarget()
	white := Color{255, 255, 255, 255}
	w := NewWorkerWithScorer(target, NewScorer(ScoreModeLab, target, white))
	w.Rnd = rand.New(rand.NewSource(1))
	current := uniformRGBA(target.Bounds(), white.NRGBA())
	w.Init(current, w.Scorer.Full(target, current))
	rect := &Rectangle{w, 20, 20, 90, 90}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		w.Energy(rect, 128)
	}
}

func BenchmarkBestColorLab(b *testing.B) {
	target := benchTarget()
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white)
	current := uniformRGBA(target.Bounds(), white.NRGBA())
	lines := (&Rectangle{NewWorkerWithScorer(target, s), 20, 20, 90, 90}).Rasterize()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s.BestColor(target, current, lines, 128)
	}
}

func BenchmarkPartialLab(b *testing.B) {
	target := benchTarget()
	white := Color{255, 255, 255, 255}
	s := NewScorer(ScoreModeLab, target, white)
	before := uniformRGBA(target.Bounds(), white.NRGBA())
	after := copyRGBA(before)
	lines := (&Rectangle{NewWorkerWithScorer(target, s), 20, 20, 90, 90}).Rasterize()
	drawLines(after, Color{123, 200, 50, 128}, lines)
	base := s.Full(target, before)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s.Partial(target, before, after, base, lines)
	}
}
