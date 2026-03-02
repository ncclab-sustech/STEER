import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch_tool.pytorchtools import EarlyStopping
from DataSample import Input_Data
from sklearn.metrics import r2_score, explained_variance_score
import numpy as np

# def test_model():
def calculate_metrics(model,data_loader,device):
    ev_list_all_batch = []
    r2_list_all_batch=[]
    mse_list_all_batch=[]
    for i, (segment_data_,input_data_) in enumerate(data_loader):
        segment_data = segment_data_[0]
        input_data = input_data_[0].float()
        # system_size = segment_data.shape[0] 
        segment_test_data = segment_data.float()
        loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(segment_test_data.to(device),input_data.to(device)) 

        reconstructed_data = data_estimate_flattened.detach()
        
        # 计算每个试验的可解释性 (EV)
        ev_list = []
        r2_list = []
        mse_list = []
        reconstructed_result = torch.permute(reconstructed_data,(0,1,3,2))

        # 计算每个 trial 的 R²
        for i in range(segment_test_data.shape[0]-1):  # 迭代每个 trial (100 trials)
            # 获取当前 trial 的数据
            real_trial = segment_test_data[i,0,1:,:]
            reconstructed_trial = reconstructed_result[i,0,:-1,:]
            # print(real_trial.shape,reconstructed_trial.shape)
            # 将该 trial 的 R² 添加到列表中
            # print(real_trial.shape,reconstructed_trial.shape)
            mse_list.append(torch.mean((real_trial.detach().cpu()-reconstructed_trial.detach().cpu())**2).item())
            r2_list.append(r2_score(real_trial.detach().cpu().numpy().T, reconstructed_trial.detach().cpu().numpy().T))
            ev_list.append(explained_variance_score(real_trial.detach().cpu().numpy().T, reconstructed_trial.detach().cpu().numpy().T))
        
        # 计算所有 trial 的平均 R²
        avg_r2_all_trials = torch.tensor(r2_list).mean().item()
        # 计算所有 trial 的平均 EV
        avg_ev_all_trials = torch.tensor(ev_list).mean().item()

        ev_list_all_batch.append(avg_ev_all_trials)
        r2_list_all_batch.append(avg_r2_all_trials)
        mse_list_all_batch.append(torch.tensor(mse_list).mean().item())
        # 计算所有 trial 的平均 R²
    avg_r2_all_batches = torch.tensor(r2_list_all_batch).mean().item()
    # 计算所有 trial 的平均 EV
    avg_ev_all_batches = torch.tensor(ev_list_all_batch).mean().item()
    print(f"Average R² across all batches: {avg_r2_all_batches}")
    # 输出最终结果
    print(f"Average Explained Variance (EV) across all batches: {avg_ev_all_batches}")
    return ev_list_all_batch, r2_list_all_batch, mse_list_all_batch,reconstructed_result

def train_model(model, optimizer, device, ckpts,param_ckpts,loss_ratio=0.99, split_size=10, shuffle=True,synthetic_data=True,epochs=2000):
    model.train()
    dataset = Input_Data(model.data,model.stimu,split_size=split_size,dataset=model.dataset)

    # 将数据按10份切分
    system_size = model.data.shape[0]
    #  = 10  # 每一份的大小
    print('system_size:',system_size)
    print('sample size:',system_size // split_size)
    num_segments=system_size // split_size
    splits = [model.data[i*split_size:(i+1)*split_size] for i in range(system_size // split_size)]

    # 随机打乱并划分为训练集和测试集
    # 随机选择7份用于训练集，剩余3份用于测试集
    torch.manual_seed(42)  # 设置随机种子以确保结果可复现
    # train_splits, test_splits = torch.utils.data.random_split(splits, [int(0.6*(system_size // split_size)), int(0.4*(system_size // split_size))])
    # print(train_splits)
    # train_data = torch.cat(train_splits, dim=0)  # 将7份数据拼接为训练集
    # test_data = torch.cat(test_splits, dim=0)  # 将3份数据拼接为测试集
    if synthetic_data:
        if model.dataset == 'continuous_attractor':
            train_data = model.data[:int(0.6*system_size)] # torch.cat([split for split in train_splits], dim=0)  #  model.data[:60] #  torch.cat([split for split in train_splits], dim=0)  # 将7份数据拼接为训练集
            test_data = model.data[int(0.6*system_size):] # torch.cat([split for split in test_splits], dim=0)  # model.data[60:] #  torch.cat([split for split in test_splits], dim=0)  # 将3份数据拼接为测试集 model.data[70:] #
        else:
            train_data = model.data[:60] # torch.cat([split for split in train_splits], dim=0)  #  model.data[:60] #  torch.cat([split for split in train_splits], dim=0)  # 将7份数据拼接为训练集
            test_data = model.data[60:] # torch.cat([split for split in test_splits], dim=0)  # model.data[60:] #  torch.cat([split for split in test_splits], dim=0)  # 将3份数据拼接为测试集 model.data[70:] #
    else:
        if model.data.shape[0]==9:
            train_data = model.data[:6] # torch.cat([split for split in train_splits], dim=0)  #  model.data[:60] #  torch.cat([split for split in train_splits], dim=0)  # 将7份数据拼接为训练集
            test_data = model.data[6:]
        else:
            train_data = model.data[:2] # torch.cat([split for split in train_splits], dim=0)  #  model.data[:60] #  torch.cat([split for split in train_splits], dim=0)  # 将7份数据拼接为训练集
            test_data = model.data[2:]
    # print('train_data shape:',train_data.shape)

    train_dataset = Input_Data(train_data,model.stimu[:int(0.6*system_size)],split_size=split_size,dataset=model.dataset)
    test_dataset = Input_Data(test_data,model.stimu[int(0.6*system_size):],split_size=split_size,dataset=model.dataset)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # print('model data:',model.data.shape)
    # train_loader = DataLoader(dataset, batch_size=10, shuffle=shuffle, num_workers=4)
    losses = []
    data_estimate_ = None
    early_stopping = EarlyStopping(patience=100, path=ckpts, verbose=False)
    for training_iteration in tqdm(range(epochs), desc="Training initialization ... ", unit=" iteration"):
        train_loss = []
        test_loss = []
        total_loss = 0
        loss = 0
        cr_loss = 0
        model.train()
        for i, (segment_data_,input_data_) in enumerate(train_loader):
            segment_data = segment_data_[0]
            input_data = input_data_[0].float()
            # print(segment_data.shape,input_data.shape)
            segment_train_data = segment_data.float()
            optimizer.zero_grad()
            loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(segment_train_data.to(device),u=input_data.to(device))
            total_loss = loss + loss_ratio * cr_loss # loss_ratio*loss + (1-loss_ratio)*cr_loss
            total_loss+= sum(p.pow(2).sum() for p in model.parameters()) * 0.0001   
            total_loss.backward()  
            optimizer.step()
        # 

            train_loss.append(total_loss.item())
        
        model.eval()
        for i, (segment_data_,input_data_) in enumerate(test_loader):
            segment_data = segment_data_[0]
            input_data = input_data_[0].float()
            # print(segment_data.shape,input_data.shape)
            segment_test_data = segment_data.float()
            loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(segment_test_data.to(device),u=input_data.to(device))
            total_loss = loss + loss_ratio * cr_loss # total_loss = loss_ratio*loss + (1-loss_ratio)*cr_loss
            total_loss+= sum(p.pow(2).sum() for p in model.parameters()) * 0.0001     
            test_loss.append(total_loss.item())
        
        
        if (training_iteration + 1) % 100 == 0:
            with torch.no_grad():
                loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(segment_test_data.to(device),u=input_data.to(device)) 
                total_loss = loss + loss_ratio*cr_loss
            print(f'iteration [{training_iteration + 1}/{epochs}], Train Loss: {np.average(train_loss)}')
            print(f'iteration [{training_iteration + 1}/{epochs}], Test Loss: {np.average(test_loss)}')
            print(f'iteration [{training_iteration + 1}/{epochs}], sde_Loss: {loss}')
            print(f'iteration [{training_iteration + 1}/{epochs}], cr_Loss: {cr_loss}')
            ev_list_all_batch, r2_list_all_batch, mse_list_all_batch,reconstructed_result = calculate_metrics(model,test_loader,device)
        if training_iteration>200:
            early_stopping(np.average(test_loss), model)
        if early_stopping.early_stop or (training_iteration+1)==epochs:
            print("Early stopping")
            model.load_state_dict(torch.load(ckpts))
            model.eval()
            with torch.no_grad():
                loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(model.data.float().to(device),u=model.stimu.float().unsqueeze(1).unsqueeze(3).to(device)) 
                total_loss = loss + loss_ratio*cr_loss
            print(f'iteration [{training_iteration + 1}/{epochs}], Train Loss: {np.average(train_loss)}')
            print(f'iteration [{training_iteration + 1}/{epochs}], Test Loss: {np.average(test_loss)}')
            print(f'iteration [{training_iteration + 1}/{epochs}], sde_Loss: {loss}')
            print(f'iteration [{training_iteration + 1}/{epochs}], cr_Loss: {cr_loss}')
            
            ev_list_all_batch, r2_list_all_batch, mse_list_all_batch,reconstructed_result = calculate_metrics(model,test_loader,device)

            torch.save({'cr': cr,
                        'cr_pred': cr_pred,
                        'real_data': segment_test_data.detach().cpu(),
                        'reconstructed_data': reconstruction.cpu(),
                        'r2':torch.tensor(r2_list_all_batch).detach().cpu(),
                        'ev':torch.tensor(ev_list_all_batch).detach().cpu(),
                        'mse':torch.tensor(mse_list_all_batch).detach().cpu()
                        }, param_ckpts)
            break
        
    model.load_state_dict(torch.load(ckpts))
    model.eval()
    with torch.no_grad():
        loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr, cr_pred = model(model.data.float().to(device),u=model.stimu.float().unsqueeze(1).unsqueeze(3).to(device))
        ev_list_all_batch, r2_list_all_batch, mse_list_all_batch,reconstructed_result = calculate_metrics(model,test_loader,device)
        # total_loss = loss + loss_ratio*cr_loss
    if model.dataset == 'continuous_attractor':
        if model.model_type=='hier_PLRNN':     
            return data_estimate_flattened,reconstruction, model.data, losses, train_data, test_data, cr, cr_pred, torch.tensor(ev_list_all_batch).mean().item(), model.W2
        else:
            return data_estimate_flattened,reconstruction, model.data, losses, train_data, test_data, cr, cr_pred, torch.tensor(ev_list_all_batch).mean().item(), model.model.LtrRNN.W
    else:
        return data_estimate_flattened,reconstruction, model.data, losses, train_data, test_data, cr, cr_pred, torch.tensor(ev_list_all_batch).mean().item()
    

def test_model(model,device,loss_ratio=0.99):
    model.eval()
    dataset = Input_Data(model.data)
    train_loader = DataLoader(dataset, batch_size=5, shuffle=True, num_workers=4)
    losses = []
    for i, segment_data in enumerate(train_loader):
        segment_data = torch.permute(segment_data,(1,0,2,3))
        segment_data = segment_data.to(torch.float32)

        loss, cr_loss, data_estimate_flattened, reconstruction, h_, h, cr = model(segment_data.to(device)) 
        total_loss = loss_ratio*loss + (1-loss_ratio)*cr_loss

        # total_loss+= sum(p.pow(2).sum() for p in model.parameters) * 0.0001     
        # total_loss = total_loss

        losses.append(total_loss.item())
    
    reconstructed_data = data_estimate_flattened.detach()
    
    return reconstructed_data, segment_data

# def main():
#     # Initialize the LongitudinalDynamics class
#     model = LongitudinalDynamics()
