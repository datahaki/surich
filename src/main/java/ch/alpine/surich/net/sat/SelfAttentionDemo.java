// code by jph
package ch.alpine.surich.net.sat;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.ExtractLayer;
import ch.alpine.subare.net.lay.LinearLayer;
import ch.alpine.subare.net.lay.NetChain;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.subare.net.lay.SelfAttentionLayer;
import ch.alpine.subare.net.lay.UnitVectorLayer;
import ch.alpine.subare.net.mod.NetModel;
import ch.alpine.subare.net.mod.NetModels;
import ch.alpine.subare.net.reg.L2Regularization;
import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.surich.net.BaseNetDemo;
import ch.alpine.surich.net.NetModelData;
import ch.alpine.surich.net.NetTrainComponent;
import ch.alpine.surich.net.NetTrainComponentSupplier;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.Round;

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
  public Integer length = 10;
  public Integer d_k = 16;
  public Scalar l2 = RealScalar.of(0.001);

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      trainingData = new FollowerData(length, v).next(randomGenerator, samples);
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      SelfAttentionLayer selfAttentionLayer = SelfAttentionLayer.of(v, d_k, false);
      selfAttentionLayer.netRegularization = L2Regularization.of(l2);
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(v), //
          selfAttentionLayer, //
          new ExtractLayer(length - 1), //
          new LinearLayer(d_k, v));
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      // Clip eval = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
      Show show = new Show();
      // show.add(DensityPlot.of((x, y) -> (Scalar) netLayer.forward(Tensors.of(x, y)), ext, foreAndBackPalettes.cdb()));
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      Tensor apply = Entrywise.eq().apply(netLayer.forwardBatch(xdata), ydata);
      Scalar ratio = Total.ofVector(apply).divide(RealScalar.of(apply.length()));
      show.setShowLabel("success: " + SI.PERCENT.unitConvert(ratio).maps(Round._2));
      show.add(ListDiscretePlot.of(Range.of(0, apply.length()), apply));
      show.render_autoIndent(graphics, list.get(0));
    };
  }
}
