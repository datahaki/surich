// code by jph
package ch.alpine.surich.net.sat;

import java.awt.Graphics;
import java.util.stream.Stream;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.ExtractLayer;
import ch.alpine.subare.net.lay.LinearLayer;
import ch.alpine.subare.net.lay.NetChain;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.subare.net.lay.SelfAttentionLayer;
import ch.alpine.subare.net.lay.UnitVectorLayer;
import ch.alpine.subare.net.mod.NetModel;
import ch.alpine.subare.net.mod.NetModels;
import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.surich.net.BaseNetDemo;
import ch.alpine.surich.net.NetModelData;
import ch.alpine.surich.net.NetTrainComponent;
import ch.alpine.surich.net.NetTrainComponentSupplier;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class SelfAttentionDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new SelfAttentionComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new SelfAttentionDemo().runStandalone();
  }
}

@ReflectionMarker
class SelfAttentionComponent extends NetTrainComponentSupplier {
  public static final Clip DOMAIN = Clips.absoluteOne();
  public Integer samples = 100;
  public Integer v = 9;
  public Integer l = 10;
  public Integer d_k = 16;

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      SynData synData = new SynData(l, v);
      Tensor tables = Tensor.of(Stream.generate(() -> synData.next(randomGenerator)) //
          .limit(samples), samples);
      // assignment of random labels to points
      trainingData = new TrainingData(tables.get(Tensor.ALL, 0), tables.get(Tensor.ALL, 1));
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(v), //
          SelfAttentionLayer.of(v, d_k, false), //
          new ExtractLayer(l - 1), //
          new LinearLayer(d_k, v));
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      // NetLayer netLayer = netModel.netLayer();
      // List<Rectangle> list = rectangles(1);
      // ForeAndBackPalettes foreAndBackPalettes = optColor.create();
      // Clip eval = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
      // CoordinateBoundingBox ext = CoordinateBoundingBox.of(eval, eval);
      // Show show = new Show();
      // show.add(DensityPlot.of((x, y) -> (Scalar) netLayer.forward(Tensors.of(x, y)), ext, foreAndBackPalettes.cdb()));
      // Tensor xdata = trainingData.xdata();
      // Tensor ydata = trainingData.ydata();
      // for (int k = 0; k < labels; ++k) {
      // Scalar label = RealScalar.of(k);
      // Tensor p0 = Tensor.of(IntStream.range(0, xdata.length()) //
      // .filter(i -> ydata.Get(i).equals(label)).mapToObj(xdata::get));
      // Showable showable = show.add(ListPlot.of(p0));
      // showable.setColor(foreAndBackPalettes.cdi().getColor(k));
      // }
      // show.add(PolygonPlot.of(cbb)).setAlpha(64);
      // show.render_autoIndent(graphics, list.get(0));
    };
  }
}
