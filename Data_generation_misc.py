# -*- coding: utf-8 -*-

import random
import itertools
import dill
import numpy as np
import random
import math

# p: the number of observed variables
# c: the number of lantent confounders
# m: the number of intermediate unobserved variables
# e: the parameter of Erdos-Renyi model
# n: the number of samples

def data_generation(p, c, m, e, n,graph_index, dataset_num,out_dir,Gaussian_noise = False):
	num_all_edges = int(p*(p-1)/2)
	num_edges = 0
	for i in range(num_all_edges):
		if random.random() < e:
			num_edges += 1


	
	variable_pairs = list(itertools.combinations(list(range(p)),2))
	random.shuffle(variable_pairs)
	causal_pairs = change_tuples2lists(variable_pairs[0:num_edges])

	variable_pairs = list(itertools.combinations(list(range(p)),2))
	random.shuffle(variable_pairs)
	confounder_pairs = change_tuples2sets(variable_pairs[0:c])

	variable_pairs = list(itertools.combinations(list(range(p)),2))
	random.shuffle(variable_pairs)
	intermediate_pairs = change_tuples2lists(variable_pairs[0:m])

	for m in range(dataset_num):
		data = np.zeros((n, p))
		confs = np.zeros((n, c))

		for i in range(p):
			data[:, i] = get_noise(n,Gaussian_noise)
		for i in range(c):
			confs[:, i] = get_noise(n,Gaussian_noise)

		for i, cpair in enumerate(confounder_pairs):
			# a UBP between confounder pairs
			cpair = list(cpair)
			cpair.sort()

			data[:,cpair[0]] += causal_func(confs[:,i])
			data[:,cpair[1]] += causal_func(confs[:,i])

		for i1 in range(p)[0:p]:
			data[:,i1] = data[:,i1] / np.std(data[:,i1])
			for i2 in range(p)[i1+1:p+1]:
				if [i1, i2] in causal_pairs:
					# i1 is a parent of i2
					data[:,i2] += causal_func(data[:,i1])
				if [i1, i2] in intermediate_pairs:
					# i1 is an ancestor of i2, with an UCP i1 -> interm -> i2
					interm = causal_func(data[:,i1])+get_noise(n,Gaussian_noise)
					interm = interm / np.std(interm)
					data[:,i2] += causal_func(interm)

		
		data_object = {"data": data, "causal_pairs": causal_pairs,
			"intermediate_pairs": intermediate_pairs,
			"confounder_pairs": confounder_pairs}
		file_path = out_dir + "/" + "data_obj_" + str(graph_index) + "_" + str(m) + ".pkl"
		csv_file = out_dir + "/" + "data_" + str(graph_index) + "_" + str(m) + ".csv"
		R_confounder_file = out_dir + "/" + "confounder_" + str(graph_index) + "_" + str(m) + ".csv"
		R_intermediate_file = out_dir + "/" + "intermediate_" + str(graph_index) + "_" + str(m)+ ".csv"
		R_causal_file = out_dir + "/" + "causal_" + str(graph_index) + "_" + str(m) + ".csv"
		with open(file_path, 'wb') as f:
			dill.dump(data_object, f)
			f.close()

		with open(csv_file, 'wb') as f:
			np.savetxt(csv_file, data, delimiter=',')
			f.close()

		# process causal pairs
		n_causal = len(causal_pairs)
		causal_mat = np.zeros((n_causal, 2))
		for i in range(n_causal):
			causal_mat[i, 0] = causal_pairs[i][0]
			causal_mat[i, 1] = causal_pairs[i][1]
		causal_mat = causal_mat.astype(int)
		with open(R_causal_file, 'wb') as f:
			np.savetxt(R_causal_file, causal_mat, delimiter=',')
			f.close()


		# process confounder pairs
		n_confounder = len(confounder_pairs)
		confounder_mat = np.zeros((n_confounder,2))

		for i in range(n_confounder):
			confounder_mat[i,0] = confounder_pairs[i].pop()
			confounder_mat[i,1] = confounder_pairs[i].pop()

		confounder_mat = confounder_mat.astype(int)


		with open(R_confounder_file, 'wb') as f:
			np.savetxt(R_confounder_file, confounder_mat, delimiter=',')
			f.close()

		n_intermediate = len(intermediate_pairs)
		intermediate_mat = np.zeros((n_intermediate, 2))

		for i in range(n_intermediate):
			intermediate_mat[i, 0] = intermediate_pairs[i][0]
			intermediate_mat[i, 1] = intermediate_pairs[i][1]
		intermediate_mat = intermediate_mat.astype(int)
		print(intermediate_mat)
		with open(R_intermediate_file, 'wb') as f:
			np.savetxt(R_intermediate_file, intermediate_mat, delimiter=',')
			f.close()




def get_noise(n, Gaussian_noise = False):
	if not Gaussian_noise:
		noise = ((np.random.rand(1, n)-0.5)*20+random.uniform(-2.0, 2.0)).reshape(n)
	else:
		scale = np.random.uniform(0.5, 2.0)
		if Gaussian_noise:
			noise = np.random.normal(loc=0, scale=scale, size=n).reshape(n)
	return noise


def create_ER_data_files(out_dir, num_of_files, p, c, m, e, n, num_dataset,Gaussian_noise = False):
	for i in range(num_of_files):
		data_generation(p, c, m, e, n,i,num_dataset,out_dir,Gaussian_noise)
	print("done")


def causal_func(cause):
	a = random.uniform(-5, 5)
	b = random.uniform(-1, 1)
	c = int(random.uniform(2, 3))

	return ((cause+a)**c)+b

def causal_func_conf(cause, c):
	# c=3
	a = random.uniform(-5, 5)
	b = random.uniform(-1, 1)
	return ((cause+a)**c)+b

def change_tuples2lists(tlist):
	llist = []
	for t in tlist:
		llist.append(list(t))
	return llist


def change_tuples2sets(tlist):
	llist = []
	for t in tlist:
		llist.append(set(t))
	return llist


def save_data(file_path, pickle_object):
	with open(file_path, 'wb') as f:
		dill.dump(pickle_object, f)


# determine whether i is an ancestor of j in the ground truth
def get_groundtruth(i,j,causal_pairs,immediate_pairs,p):
	import networkx as net
	ad_matrix = np.zeros((p,p))
	for v in causal_pairs:
		ad_matrix[v[1],v[0]] = 1
	for v in immediate_pairs:
		ad_matrix[v[1],v[0]] = 1
	g = net.DiGraph(ad_matrix.T)
	ancestor_j = net.ancestors(g,j)
	if i in ancestor_j:
		return True
	else:
		return False

def is_ancestor(i,j,adj_mat):
	import networkx as net
	adj_mat[np.isnan(adj_mat)] = 0
	g = net.DiGraph(adj_mat.T)
	ancestor_j = net.ancestors(g, j)
	if i in ancestor_j:
		return True
	else:
		return False

