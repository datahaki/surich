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
import ch.alpine.subnet.lay.att.MultiHeadSelfAttentionLayer;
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
class TallyDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new TallyComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new TallyDemo().runStandalone();
  }
}

@ReflectionMarker
class TallyComponent extends NetTrainComponentSupplier {
  public Integer samples = 100;
  public Integer v = 9;
  public Integer length = 8;
  public Integer d_k = 16;
  public Boolean causal = false;
  public Scalar l2 = RealScalar.of(0.001);
  public Integer numHeads = 2;
  public Integer d_head = 8;

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;
    final TrainingData validateData;

    TrainingData createTrainingData() {
      return new TallyData(length, v).next(randomGenerator, samples);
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
      // new LinearLayer(d_k, length - 1)); // {0,1,...,length-2}
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      //////////////////
      // int numClasses = length - 1; // counts 0 .. length - 2
      // RopeSelfAttentionLayer attentionLayer = RopeSelfAttentionLayer.of(v, d_k, false);
      // attentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(d_k, numClasses);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      ////////////////////
      // int numClasses = length - 1;
      // MultiHeadSelfAttentionLayer attentionLayer = MultiHeadSelfAttentionLayer.of(v, numHeads, d_head, false);
      // attentionLayer.netRegularization = L2Regularization.of(l2);
      // LinearLayer linearLayer = new LinearLayer(numHeads * d_head, numClasses);
      // linearLayer.netRegularization = L2Regularization.of(l2);
      // NetLayer netLayer = NetChain.join( //
      // new UnitVectorLayer(v), //
      // attentionLayer, //
      // new ExtractLayer(length - 1), //
      // linearLayer);
      // NetModel netModel = NetModels.softmax_argMax(netLayer);
      int numClasses = length - 1;
      MultiHeadSelfAttentionLayer attentionLayer = MultiHeadSelfAttentionLayer.of(v, numHeads, d_head, false);
      attentionLayer.netRegularization = L2Regularization.of(l2);
      LinearLayer linearLayer = new LinearLayer(v, numClasses);
      linearLayer.netRegularization = L2Regularization.of(l2);
      NetLayer netLayer = NetChain.join( //
          new UnitVectorLayer(v), //
          attentionLayer, //
          new ExtractLayer(length - 1), //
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
