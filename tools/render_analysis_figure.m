function output = render_analysis_figure(folder, selection, format, output)
% Recreate a Web analysis figure from analysis.mat and analysis.json.
% selection is a vector of one-based plot numbers; curves share one axis.
if nargin < 1 || isempty(folder), folder = fileparts(mfilename('fullpath')); end
if nargin < 2 || isempty(selection), selection = 1; end
if nargin < 3 || isempty(format), format = 'fig'; end
if nargin < 4, output = fullfile(folder, ['analysis_plot.' format]); end
a = load(fullfile(folder, 'analysis.mat'));
meta = jsondecode(fileread(fullfile(folder, 'analysis.json')));
fig = figure('Visible','off','Color','w');
cleanup = onCleanup(@()close(fig));
ax = axes(fig); hold(ax,'on');
for i = selection(:).'
    if iscell(meta.plots), p = meta.plots{i}; else, p = meta.plots(i); end
    if strcmp(p.kind,'map')
        z = a.(p.key);
        if isfield(p,'component') && ~isempty(p.component), z=z(:,:,p.component+1); end
        if isfield(p,'x') && isfield(p,'y')
            imagesc(ax,a.(p.x),a.(p.y),double(z));
        else
            imagesc(ax,double(z));
        end
        set(ax,'YDir','normal'); axis(ax,'tight'); colorbar(ax);
    else
        x=a.(p.x); y=a.(p.y);
        if ischar(x) || isstring(x) || iscellstr(x)
            bar(ax,categorical(cellstr(x)),y,'DisplayName',p.name);
        elseif strcmp(p.y,'signed_PM')
            stem(ax,x,y,'DisplayName',p.name);
        else
            plot(ax,x,y,'DisplayName',p.name);
        end
        legend(ax,'show','Interpreter','none');
    end
end
title(ax,p.name,'Interpreter','none'); grid(ax,'on');
switch format
    case 'fig', savefig(fig,output);
    case 'png', exportgraphics(fig,output,'Resolution',360);
    case 'tiff', exportgraphics(fig,output,'Resolution',600);
    case 'svg', exportgraphics(fig,output,'ContentType','vector');
    otherwise, error('Unsupported figure format.');
end
end
