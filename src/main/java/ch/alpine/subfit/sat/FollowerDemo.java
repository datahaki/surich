// code by jph
package ch.alpine.subfit.sat;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.GraphicsGrid;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.att.RopeSelfAttentionLayer;
import ch.alpine.subnet.lay.cnv.Convolution1DLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.lin.LinearLayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Round;

@ReflectionMarker
class FollowerDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new FollowerComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new FollowerDemo().runStandalone();
  }
}

@ReflectionMarker
class FollowerComponent extends NetTrainComponentSupplier {
  public Integer samples = 100;
  public Integer v = 9;
  public Integer length = 8;
  public Integer d_k = 24;
  public Boolean causal = false;
  public Scalar l2 = RealScalar.of(0.001);

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;
    final TrainingData validateData;

    TrainingData createTrainingData() {
      return new FollowerData(length, v).next(randomGenerator, samples);
    }

    public InnerComponent() {
      super(seed);
      trainingData = createTrainingData();
      validateData = createTrainingData();
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      // SelfAttentionLayer selfAttentionLayer = SelfAttentionLayer.of(v, d_k, causal);
      // selfAttentionLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // selfAttentionLayer, //
      // new ExtractLayer(length - 1), //
      // new LinearLayer(d_k, v));
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      ///////////////
      // RopeSelfAttentionLayer ropeAttentionLayer = RopeSelfAttentionLayer.of(v, d_k, causal);
      // ropeAttentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(d_k, v);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // ropeAttentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      ///////////////
      // int dHidden = d_k;
      // RopeSelfAttentionLayer attn1 = RopeSelfAttentionLayer.of(v, dHidden, causal);
      // attn1.netRegularization = L2Regularization.of(l2);
      // RopeSelfAttentionLayer attn2 = RopeSelfAttentionLayer.of(dHidden, dHidden, causal);
      // attn2.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(dHidden, v);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attn1, //
      // attn2, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      ///////////////////
      boolean bias = true;
      int kernelSize = 2;
      int extractIndex = length - kernelSize; // adjust to length - 1 if Convolution1DLayer pads to preserve length
      Convolution1DLayer conv1D = Convolution1DLayer.of(bias, kernelSize, v, d_k);
      conv1D.netRegularization = L2Regularization.of(l2);
      RopeSelfAttentionLayer ropeAttentionLayer = RopeSelfAttentionLayer.of(d_k, d_k, causal);
      ropeAttentionLayer.netRegularization = L2Regularization.of(l2);
      LinearLayer linearLayer = new LinearLayer(d_k, v);
      linearLayer.netRegularization = L2Regularization.of(l2);
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(v), //
          conv1D, //
          ropeAttentionLayer, //
          new ExtractLayer(extractIndex), //
          linearLayer);
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, trainingData);
    }

    private Show eval(NetLayer netLayer, String string, TrainingData trainingData) {
      Show show = new Show();
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      Tensor apply = Entrywise.eq().apply(netLayer.forwardBatch(xdata), ydata);
      Scalar ratio = Total.ofVector(apply).divide(RealScalar.of(apply.length()));
      show.setShowLabel(string + " data success: " + SI.PERCENT.unitConvert(ratio).maps(Round._2));
      show.add(ListDiscretePlot.of(Range.of(0, apply.length()), apply));
      return show;
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = GraphicsGrid.column(2, rectangles(1).get(0));
      eval(netLayer, "training", trainingData).render_autoIndent(graphics, list.get(0));
      eval(netLayer, "validate", validateData).render_autoIndent(graphics, list.get(1));
    };
  }
}
