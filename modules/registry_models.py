from modules.models.dgcnn.dgcnn import DGCNNFactory
from modules.models.point_transformer.pointtransformer import PointTransformerFactory
from modules.models.pointnetpp.pointnetpp import PointNetPPFactory


MODEL_REGISTRY = {
"pointnetpp": PointNetPPFactory,
"dgcnn": DGCNNFactory,
"pointtransformer": PointTransformerFactory,
}