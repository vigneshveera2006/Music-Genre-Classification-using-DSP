function [pred, votes] = knnPredict(Xtrain, ytrain, Xtest, k, nClasses)
% KNNPREDICT  k-Nearest-Neighbour classifier (Euclidean distance).
%   ytrain : numeric labels 1..nClasses
%   pred   : predicted label for every row of Xtest
%   votes  : nTest x nClasses matrix of neighbour votes

D = sqrt(max(sum(Xtest.^2, 2) + sum(Xtrain.^2, 2)' - 2 * (Xtest * Xtrain'), 0));
[~, ord] = sort(D, 2);
nn = reshape(ytrain(ord(:, 1:k)), size(Xtest, 1), k);

votes = zeros(size(Xtest, 1), nClasses);
for c = 1:nClasses
    votes(:, c) = sum(nn == c, 2);
end
[~, pred] = max(votes, [], 2);
end
