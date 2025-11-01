import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.neighbors import NearestNeighbors  # 添加KNN导入


# class GENELink(nn.Module):
#     def __init__(self, input_dim, hidden1_dim, hidden2_dim, hidden3_dim, output_dim, num_head1, num_head2,
#                  alpha, device, type, reduction):
#         super(GENELink, self).__init__()
#         self.num_head1 = num_head1
#         self.num_head2 = num_head2
#         self.device = device
#         self.alpha = alpha
#         self.type = type
#         self.reduction = reduction
#
#         if self.reduction == 'mean':
#             self.hidden1_dim = hidden1_dim
#             self.hidden2_dim = hidden2_dim
#         elif self.reduction == 'concate':
#             self.hidden1_dim = num_head1*hidden1_dim
#             self.hidden2_dim = num_head2*hidden2_dim
#
#         self.ConvLayer1 = [AttentionLayer(
#             input_dim, hidden1_dim, alpha) for _ in range(num_head1)]
#         for i, attention in enumerate(self.ConvLayer1):
#             self.add_module('ConvLayer1_AttentionHead{}'.format(i), attention)
#
#         self.ConvLayer2 = [AttentionLayer(
#             self.hidden1_dim, hidden2_dim, alpha) for _ in range(num_head2)]
#         for i, attention in enumerate(self.ConvLayer2):
#             self.add_module('ConvLayer2_AttentionHead{}'.format(i), attention)
#
#         self.tf_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
#         self.target_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
#
#         self.tf_linear2 = nn.Linear(hidden3_dim, output_dim)
#         self.target_linear2 = nn.Linear(hidden3_dim, output_dim)
#
#         if self.type == 'MLP':
#             self.linear = nn.Linear(2*output_dim, 2)
#
#         self.reset_parameters()

class GENELink(nn.Module):
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, hidden3_dim, output_dim, num_head1, num_head2,
                 alpha, device, type, reduction, cell_feature_dim=None, cell_hidden_dim=32):
        print("开始GENELink（原始GAT模块）初始化init")
        super(GENELink, self).__init__()
        self.num_head1 = num_head1
        self.num_head2 = num_head2
        self.device = device
        self.alpha = alpha
        self.type = type
        self.reduction = reduction

        if self.reduction == 'mean':
            self.hidden1_dim = hidden1_dim
            self.hidden2_dim = hidden2_dim
        elif self.reduction == 'concate':
            self.hidden1_dim = num_head1 * hidden1_dim
            self.hidden2_dim = num_head2 * hidden2_dim

        self.ConvLayer1 = [AttentionLayer(
            input_dim, hidden1_dim, alpha) for _ in range(num_head1)]
        for i, attention in enumerate(self.ConvLayer1):
            self.add_module('ConvLayer1_AttentionHead{}'.format(i), attention)

        self.ConvLayer2 = [AttentionLayer(
            self.hidden1_dim, hidden2_dim, alpha) for _ in range(num_head2)]
        for i, attention in enumerate(self.ConvLayer2):
            self.add_module('ConvLayer2_AttentionHead{}'.format(i), attention)

        self.tf_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
        self.target_linear1 = nn.Linear(hidden2_dim, hidden3_dim)

        self.tf_linear2 = nn.Linear(hidden3_dim, output_dim)
        self.target_linear2 = nn.Linear(hidden3_dim, output_dim)

        # 添加细胞GCN
        print("检查是否存在细胞GCN")
        if cell_feature_dim is not None:
            print("存在细胞GCN")
            self.cell_gcn = CellGCN(
                input_dim=cell_feature_dim,
                hidden_dim=cell_hidden_dim,
                output_dim=output_dim,  # 与基因特征维度相同
                alpha=alpha
            )
            self.use_cell_features = True
            # 修改MLP输入维度以包含细胞特征
            if self.type == 'MLP':
                self.linear = nn.Linear(4 * output_dim,
                                        2)  # tf_embed + target_embed + tf_cell_feature + target_cell_feature
        else:
            print("不存在细胞GCN")
            self.use_cell_features = False
            if self.type == 'MLP':
                self.linear = nn.Linear(2 * output_dim, 2)

        self.reset_parameters()
        print("初始化GENELink完毕")

    def reset_parameters(self):

        for attention in self.ConvLayer1:
            attention.reset_parameters()

        for attention in self.ConvLayer2:
            attention.reset_parameters()

        nn.init.xavier_uniform_(self.tf_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.tf_linear2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear2.weight, gain=1.414)


    # def encode(self, x, adj):
    #
    #     if self.reduction == 'concate':
    #         x = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
    #         x = F.elu(x)
    #     elif self.reduction == 'mean':
    #         x = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
    #         x = F.elu(x)
    #     else:
    #         raise TypeError
    #
    #     out = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer2]), dim=0)
    #     return out

    def encode(self, x, adj):

        if self.reduction == 'concate':
            x = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
            x = F.elu(x)
        elif self.reduction == 'mean':
            x = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
            x = F.elu(x)
        else:
            raise TypeError

        out = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer2]), dim=0)

        return out

    def get_top_cell_features(self, expression_matrix, cell_features, top_k=20):
        """
        获取每个基因在表达量最高的top_k个细胞的平均特征
        expression_matrix: 基因表达矩阵 [n_genes, n_cells]
        cell_features: 细胞特征矩阵 [n_cells, feature_dim]
        top_k: 取前k个最高表达的细胞
        return: 基因的细胞表达特征 [n_genes, feature_dim]
        """
        print(
            f"开始获取基因的topK表达量细胞 GENELink.get_top_cell_features: expression_matrix.shape={expression_matrix.shape}, cell_features.shape={cell_features.shape}, top_k={top_k}")
        n_genes, n_cells = expression_matrix.shape

        # 对每个基因，找到表达量最高的top_k个细胞的索引
        _, top_indices = torch.topk(expression_matrix, k=top_k, dim=1)

        # 收集这些细胞的特征并求平均
        gene_cell_features = []
        for i in range(n_genes):
            top_cell_indices = top_indices[i]
            top_features = cell_features[top_cell_indices]
            avg_features = torch.mean(top_features, dim=0)
            gene_cell_features.append(avg_features)
        result = torch.stack(gene_cell_features)
        print(f"结束 GENELink.get_top_cell_features: 输出维度={result.shape}")
        return torch.stack(gene_cell_features)

    # def decode(self, tf_embed, target_embed):
    #
    #     if self.type == 'dot':
    #         prob = torch.mul(tf_embed, target_embed)
    #         prob = torch.sum(prob, dim=1).view(-1, 1)
    #         return prob
    #     elif self.type == 'cosine':
    #         prob = torch.cosine_similarity(
    #             tf_embed, target_embed, dim=1).view(-1, 1)
    #         return prob
    #     elif self.type == 'MLP':
    #         h = torch.cat([tf_embed, target_embed], dim=1)
    #         prob = self.linear(h)
    #         return prob
    #     else:
    #         raise TypeError(r'{} is not available'.format(self.type))

    def decode(self, tf_embed, target_embed, tf_cell_features=None, target_cell_features=None):
        print(f"开始生成链接预测概率")
        if self.type == 'dot':
            print("使用点积")
            if self.use_cell_features and tf_cell_features is not None and target_cell_features is not None:
                # 结合细胞特征：将基因嵌入和细胞特征拼接
                tf_combined = torch.cat([tf_embed, tf_cell_features], dim=1)
                target_combined = torch.cat([target_embed, target_cell_features], dim=1)
                prob = torch.mul(tf_combined, target_combined)
                prob = torch.sum(prob, dim=1).view(-1, 1)
            else:
                prob = torch.mul(tf_embed, target_embed)
                prob = torch.sum(prob, dim=1).view(-1, 1)
                print(f"结束 GENELink.decode (dot): 输出维度={prob.shape}")
            return prob

        elif self.type == 'cosine':
            print("使用余弦相似度")
            if self.use_cell_features and tf_cell_features is not None and target_cell_features is not None:
                tf_combined = torch.cat([tf_embed, tf_cell_features], dim=1)
                target_combined = torch.cat([target_embed, target_cell_features], dim=1)
                prob = torch.cosine_similarity(tf_combined, target_combined, dim=1).view(-1, 1)
            else:
                prob = torch.cosine_similarity(tf_embed, target_embed, dim=1).view(-1, 1)
                print(f"结束 GENELink.decode (cosine): 输出维度={prob.shape}")
            return prob

        elif self.type == 'MLP':
            print("使用MLP")
            if self.use_cell_features and tf_cell_features is not None and target_cell_features is not None:
                # 拼接TF特征、靶基因特征和对应的细胞特征
                h = torch.cat([tf_embed, target_embed, tf_cell_features, target_cell_features], dim=1)
            else:
                h = torch.cat([tf_embed, target_embed], dim=1)
            prob = self.linear(h)
            print(f"结束 GENELink.decode (MLP): 输出维度={prob.shape}")
            return prob
        else:
            raise TypeError(r'{} is not available'.format(self.type))

    # def forward(self, x, adj, train_sample):
    #
    #     embed = self.encode(x, adj)
    #
    #     tf_embed = self.tf_linear1(embed)
    #     tf_embed = F.leaky_relu(tf_embed)
    #     tf_embed = F.dropout(tf_embed, p=0.01)
    #     tf_embed = self.tf_linear2(tf_embed)
    #     tf_embed = F.leaky_relu(tf_embed)
    #
    #     target_embed = self.target_linear1(embed)
    #     target_embed = F.leaky_relu(target_embed)
    #     target_embed = F.dropout(target_embed, p=0.01)
    #     target_embed = self.target_linear2(target_embed)
    #     target_embed = F.leaky_relu(target_embed)
    #
    #     self.tf_ouput = tf_embed
    #     self.target_output = target_embed
    #
    #     train_tf = tf_embed[train_sample[:, 0]]
    #     train_target = target_embed[train_sample[:, 1]]
    #     pred = self.decode(train_tf, train_target)
    #
    #     return embed, tf_embed, target_embed, pred

    def forward(self, x, adj, train_sample, cell_features=None, cell_adj=None, expression_matrix=None):
        # 基因特征编码
        embed = self.encode(x, adj)

        tf_embed = self.tf_linear1(embed)
        tf_embed = F.leaky_relu(tf_embed)
        tf_embed = F.dropout(tf_embed, p=0.01)
        tf_embed = self.tf_linear2(tf_embed)
        tf_embed = F.leaky_relu(tf_embed)

        target_embed = self.target_linear1(embed)
        target_embed = F.leaky_relu(target_embed)
        target_embed = F.dropout(target_embed, p=0.01)
        target_embed = self.target_linear2(target_embed)
        target_embed = F.leaky_relu(target_embed)

        # 细胞特征学习
        print("开始尝试细胞特征学习")
        if self.use_cell_features and cell_features is not None and cell_adj is not None:
            print("检测到细胞特征，开始")
            cell_embed = self.cell_gcn(cell_features, cell_adj)

            # 获取每个基因对应的细胞特征
            if expression_matrix is not None:
                gene_cell_features = self.get_top_cell_features(expression_matrix, cell_embed)
                tf_cell_features = gene_cell_features[train_sample[:, 0]]
                target_cell_features = gene_cell_features[train_sample[:, 1]]
            else:
                tf_cell_features = None
                target_cell_features = None
        else:
            print("未检测到细胞特征")
            tf_cell_features = None
            target_cell_features = None

        self.tf_ouput = tf_embed
        self.target_output = target_embed

        train_tf = tf_embed[train_sample[:, 0]]
        train_target = target_embed[train_sample[:, 1]]

        pred = self.decode(train_tf, train_target, tf_cell_features, target_cell_features)


        return embed, tf_embed, target_embed, pred

    def get_embedding(self):

        return self.tf_ouput, self.target_output

    # def get_embedding(self):
    #     return self.tf_ouput, self.target_output


class AttentionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, alpha=0.2, bias=True):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha

        self.weight = nn.Parameter(
            torch.FloatTensor(self.input_dim, self.output_dim))
        self.weight_interact = nn.Parameter(
            torch.FloatTensor(self.input_dim, self.output_dim))
        self.a = nn.Parameter(torch.zeros(size=(2 * self.output_dim, 1)))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.output_dim))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_interact.data, gain=1.414)
        if self.bias is not None:
            self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def _prepare_attentional_mechanism_input(self, x):

        Wh1 = torch.matmul(x, self.a[:self.output_dim, :])
        Wh2 = torch.matmul(x, self.a[self.output_dim:, :])
        e = F.leaky_relu(Wh1 + Wh2.T, negative_slope=self.alpha)
        return e

    def forward(self, x, adj):

        h = torch.matmul(x, self.weight)  # h = XW
        e = self._prepare_attentional_mechanism_input(h)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj.to_dense() > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)

        attention = F.dropout(attention, training=self.training)
        h_pass = torch.matmul(attention, h)

        output_data = h_pass

        output_data = F.leaky_relu(output_data, negative_slope=self.alpha)
        output_data = F.normalize(output_data, p=2, dim=1)

        if self.bias is not None:
            output_data = output_data + self.bias

        return output_data


class CellGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, alpha=0.2):
        print(f"开始细胞GCN层初始化，输入参数:")
        print(f"  - input_dim: {input_dim} (细胞特征维度)")
        print(f"  - hidden_dim: {hidden_dim} (隐藏层维度)")
        print(f"  - output_dim: {output_dim} (输出维度)")
        print(f"  - alpha: {alpha} (LeakyReLU负斜率)")
        super(CellGCN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.alpha = alpha

        self.weight1 = nn.Parameter(torch.FloatTensor(input_dim, hidden_dim))
        self.weight2 = nn.Parameter(torch.FloatTensor(hidden_dim, output_dim))

        self.reset_parameters()
        print("结束 CellGCN.__init__: 初始化完成")
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight1.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight2.data, gain=1.414)

    def forward(self, x, adj):
        # x: 细胞特征矩阵 [N_cells, input_dim]
        # adj: 细胞邻接矩阵 [N_cells, N_cells]
        # 第一层GCN
        h = torch.matmul(x, self.weight1)
        h = torch.matmul(adj, h)
        h = F.leaky_relu(h, negative_slope=self.alpha)

        # 第二层GCN
        h = torch.matmul(h, self.weight2)
        h = torch.matmul(adj, h)
        h = F.leaky_relu(h, negative_slope=self.alpha)

        return h


def create_cell_adjacency_matrix(cell_features, n_neighbors=20):
    """
    基于细胞特征的KNN创建邻接矩阵
    cell_features: 细胞特征矩阵 [N_cells, feature_dim]
    return: 邻接矩阵 [N_cells, N_cells]
    """
    print(f"开始基于细胞特征的KNN创建邻接矩阵 create_cell_adjacency_matrix: cell_features.shape={cell_features.shape}, n_neighbors={n_neighbors}")
    n_cells = cell_features.shape[0]

    # 使用KNN找到每个细胞的邻居
    knn = NearestNeighbors(n_neighbors=n_neighbors + 1)  # +1 包括自身
    knn.fit(cell_features)
    distances, indices = knn.kneighbors(cell_features)

    # 创建邻接矩阵
    adj = np.zeros((n_cells, n_cells))
    for i in range(n_cells):
        adj[i, indices[i]] = 1.0

    # 确保对称性（可选，取决于你的需求）
    adj = np.maximum(adj, adj.T)

    # 归一化
    rowsum = np.array(adj.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    adj_normalized = adj * r_inv[:, np.newaxis]
    result = torch.FloatTensor(adj_normalized)
    print(f"结束 create_cell_adjacency_matrix: 输出维度={result.shape}")
    return torch.FloatTensor(adj_normalized)
