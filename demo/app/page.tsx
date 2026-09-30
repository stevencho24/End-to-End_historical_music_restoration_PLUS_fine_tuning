import { AudioDemoGrid } from "@/components/audio/AudioDemoGrid";
import { PlaybackProvider } from "@/components/audio/PlaybackProvider";
import { DatasetSummary } from "@/components/dataset/DatasetSummary";
import { Footer } from "@/components/Footer";
import { Hero } from "@/components/Hero";
import { DegradationDiagram } from "@/components/method/DegradationDiagram";
import { PipelineDiagram } from "@/components/method/PipelineDiagram";
import { Navbar } from "@/components/Navbar";
import { PaperSection } from "@/components/PaperSection";
import { MOSResults } from "@/components/results/MOSResults";
import { historicalExamples, rewardFineTuningExamples } from "@/data/audioExamples";

export default function Home() {
  return (
    <PlaybackProvider>
      <Navbar />
      <main>
        <Hero />

        <section className="section audio-section" id="demo" aria-labelledby="demo-title">
          <div className="container">
            <div className="section-heading"><p className="eyebrow">Audio demonstration</p><h2 id="demo-title">Listen to the restoration</h2><p>Switch between versions while playback remains synchronized. Headphones recommended.</p></div>
            <AudioDemoGrid examples={historicalExamples} />
          </div>
        </section>

        <section className="section reward-audio-section" id="reward-demo" aria-labelledby="reward-demo-title">
          <div className="container">
            <div className="section-heading">
              <p className="eyebrow">Reward fine-tuning</p>
              <h2 id="reward-demo-title">Four reward fine-tuning methods</h2>
              <p>Ten aligned excerpts compare the base model with AA-PQ, SongBench Instrument, SongBench Mixing, and the conservative AA-PQ + SongBench reward. The historical input is an anchor, not a restoration method. Standalone SongBench Instrument + Mixing is intentionally excluded.</p>
            </div>
            <div className="positioning-grid" aria-label="Compound reward metric overview">
              <article className="comparison-panel muted-panel">
                <p className="eyebrow">Broad quality</p>
                <h3>AA-PQ</h3>
                <p>A reference-free AudioBox Aesthetics estimate of production quality. It supplies a broad perceptual signal without requiring a clean target recording.</p>
              </article>
              <article className="comparison-panel muted-panel">
                <p className="eyebrow">Music-specific quality</p>
                <h3>SongBench</h3>
                <p>Instrument assesses realism and acoustic fidelity; Mixing assesses track balance and spatial clarity. Their mean adds musical-production detail that AA-PQ alone may miss.</p>
              </article>
              <article className="comparison-panel muted-panel">
                <p className="eyebrow">Balanced agreement</p>
                <h3>Combined reward</h3>
                <p>Both signals are normalized separately and the lower score becomes the reward. This conservative rule favors candidates that improve both metrics and limits one-score shortcuts.</p>
                <code>min(z(AA-PQ), z(SongBench)) = 0.5 z(AA-PQ) + 0.5 z(SongBench) - 0.5 |z(AA-PQ) - z(SongBench)|</code>
              </article>
            </div>
            <AudioDemoGrid examples={rewardFineTuningExamples} />
          </div>
        </section>

        <section className="section motivation-section" aria-labelledby="motivation-title">
          <div className="container">
            <div className="section-heading"><p className="eyebrow">The problem</p><h2 id="motivation-title">Why historical music restoration?</h2></div>
            <div className="motivation-copy">
              <p className="lead">Many of the greatest musicians&apos; works are hard to fully appreciate because they survive only through poor acoustic recordings.</p>
              <p>Beginning with the phonograph in 1877, performances were captured mechanically onto cylinders and later 78-rpm discs. Electrical recording became widespread around 1925 and rapidly improved fidelity, but earlier recordings retained interacting bandwidth loss, coloration, distortion, hiss, and clicks. Existing methods usually address only a subset of these historical degradations.</p>
            </div>
            <DegradationDiagram />
          </div>
        </section>

        <section className="section method-section" id="method" aria-labelledby="method-title">
          <div className="container">
            <div className="section-heading"><p className="eyebrow">Method</p><h2 id="method-title">Synthetic degradation + latent restoration</h2><p>SAMECFM is trained with Full-Orchestra + Section (FOS) data. It learns a conditional velocity field between degraded and clean SAME-L latents, then decodes the restored representation at 44.1 kHz.</p></div>
            <PipelineDiagram />
          </div>
        </section>

        <section className="section results-section" id="results" aria-labelledby="results-title">
          <div className="container">
            <div className="section-heading"><p className="eyebrow">Evaluation</p><h2 id="results-title">Subjective listening results</h2><p>MOS-Q measures overall audio quality; MOS-P measures preservation of the essential musical content.</p></div>
            <MOSResults />
          </div>
        </section>

        <DatasetSummary />
        <PaperSection />
      </main>
      <Footer />
    </PlaybackProvider>
  );
}
