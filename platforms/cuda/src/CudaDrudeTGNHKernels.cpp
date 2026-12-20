/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit originating from   *
 * Simbios, the NIH National Center for Physics-Based Simulation of           *
 * Biological Structures at Stanford, funded under the NIH Roadmap for        *
 * Medical Research, grant U54 GM072970. See https://simtk.org.               *
 *                                                                            *
 * Portions copyright (c) 2013-2015 Stanford University and the Authors.      *
 * Authors: Peter Eastman                                                     *
 * Contributors:                                                              *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included in *
 * all copies or substantial portions of the Software.                        *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,    *
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR      *
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE  *
 * USE OR OTHER DEALINGS IN THE SOFTWARE.                                     *
 * -------------------------------------------------------------------------- */

#include "CudaDrudeTGNHKernels.h"
#include "CudaDrudeTGNHKernelSources.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/CMMotionRemover.h"
#include "CudaBondedUtilities.h"
#include "CudaForceInfo.h"
#include "CudaIntegrationUtilities.h"
#include "SimTKOpenMMRealType.h"
#include <algorithm>
#include <set>
#include <typeinfo>
#include <iostream>
#include <sys/time.h>



using namespace OpenMM;
using namespace std;

namespace {
// The context owns the listener, so share the flag rather than retaining
// a pointer to the integrator kernel (which may be destroyed first).
class TGNHReorderListener : public ComputeContext::ReorderListener {
    std::shared_ptr<bool> dirty;
public:
    explicit TGNHReorderListener(std::shared_ptr<bool> flag) : dirty(flag) {}
    void execute() override { *dirty = true; }
};
}


CudaIntegrateDrudeTGNHStepKernel::~CudaIntegrateDrudeTGNHStepKernel() {
    if (normalParticles != NULL)
        delete normalParticles;
    if (pairParticles != NULL)
        delete pairParticles;
    if (vscaleFactors != NULL)
        delete vscaleFactors;
    if (particleResId != NULL)
        delete particleResId;
    if (particleTempGroup != NULL)
        delete particleTempGroup;
    if (particlesInResidues != NULL)
        delete particlesInResidues;
    if (residueMembers != NULL)
        delete residueMembers;
    if (comVelm != NULL)
        delete comVelm;
    if (kineticEnergyBuffer != NULL)
        delete kineticEnergyBuffer;
    if (kineticEnergies != NULL)
        delete kineticEnergies;
}

void CudaIntegrateDrudeTGNHStepKernel::initialize(const System& system, const DrudeTGNHIntegrator& integrator, const DrudeForce& force) {
    cu.getPlatformData().initializeContexts(system);

    // Ensure that the CUDA context is current before uploading
    // particle arrays, as required by newer OpenMM versions.
    cu.setAsCurrent();

    KESum = 0.0;
    drudeDof = 0;
    drudekbT = BOLTZ * integrator.getDrudeTemperature();
    realkbT = BOLTZ * integrator.getTemperature();

    int numDrudeSteps = integrator.getDrudeStepsPerRealStep();
    int numNHChains = integrator.getNumNHChains();

    // initialize residue masses to zero
    int numResidues = integrator.getNumResidues();
    for (int i=0; i < numResidues; i++)
        particlesInResiduesVec.push_back(make_int2(0,-1));


    // initialize eta values to zero
    int numTempGroups = integrator.getNumTempGroups();
    etaMass = std::vector<vector<double> >(numTempGroups+2, std::vector<double>(numNHChains, 0.0));
    eta = std::vector<vector<double> >(numTempGroups+2, std::vector<double>(numNHChains, 0.0));
    etaDot = std::vector<vector<double> >(numTempGroups+2, std::vector<double>(numNHChains+1, 0.0));
    etaDotDot = std::vector<vector<double> >(numTempGroups+2, std::vector<double>(numNHChains, 0.0));
    std::vector<double> tempGroupRedMass(numTempGroups+1,0.0);

    /*eta.resize(numTempGroups+1, std::vector<double>(numNHChains));
    etaDot.resize(numTempGroups+1, std::vector<double>(numNHChains+1));
    etaDotDot.resize(numTempGroups+1, std::vector<double>(numNHChains)); */
    for (int i=0; i < numTempGroups+2; i++) {
        tempGroupDof.push_back(0);
        vscaleFactorsVec.push_back(1.0);
    }


    // Identify particle pairs and ordinary particles.
    
    set<int> particles;
    vector<vector<int> > members(numResidues);

    for (int i = 0; i < system.getNumParticles(); i++) {
        int tg;
        particles.insert(i);
        integrator.getParticleTempGroup(i, tg);
        particleTempGroupVec.push_back(tg);
        int resid = integrator.getParticleResId(i);
        particleResIdVec.push_back(resid);
        members[resid].push_back(i);
        double mass = system.getParticleMass(i);
        double resInvMass = integrator.getResInvMass(resid);
        if (mass != 0.0) {
            tempGroupDof[tg] += 3;
            if (integrator.getUseCOMTempGroup()) {
                tempGroupRedMass[tg] += 3 * mass * resInvMass;
            }
        }
    }
    for (int i = 0; i < force.getNumParticles(); i++) {
        int p, p1, p2, p3, p4;
        int tg, tg1;
        double charge, polarizability, aniso12, aniso34;
        double m, m1;
        force.getParticleParameters(i, p, p1, p2, p3, p4, charge, polarizability, aniso12, aniso34);
        // Velocity updates are performed in place, so pairs must not overlap.
        if (!particles.count(p) || !particles.count(p1) || p == p1)
            throw OpenMMException("TGNH requires disjoint Drude pairs");
        particles.erase(p);
        particles.erase(p1);
        integrator.getParticleTempGroup(p, tg);
        integrator.getParticleTempGroup(p1, tg1);
        if (tg != tg1)
            throw OpenMMException("Temperature group for drude particle must be the same as the parent particle");
        pairParticleVec.push_back(make_int2(p, p1));
        tempGroupDof[tg] -= 3;
        drudeDof += 3;
    }
    // Store explicit molecule membership: particle indices need not be consecutive.
    // Each int2 holds the member count and offset into the flattened list.
    for (int i = 0; i < numResidues; i++) {
        particlesInResiduesVec[i] = make_int2((int) members[i].size(), (int) residueMembersVec.size());
        residueMembersVec.insert(residueMembersVec.end(), members[i].begin(), members[i].end());
    }
    normalParticleVec.insert(normalParticleVec.begin(), particles.begin(), particles.end());
    normalParticles = CudaArray::create<int>(cu, max((int) normalParticleVec.size(), 1), "drudeNormalParticles");
    pairParticles = CudaArray::create<int2>(cu, max((int) pairParticleVec.size(), 1), "drudePairParticles");
    particleResId = CudaArray::create<int>(cu, max((int) particleResIdVec.size(), 1), "drudeParticleResId");
    particleTempGroup = CudaArray::create<int>(cu, max((int) particleTempGroupVec.size(), 1), "drudeParticleTempGroups");
    particlesInResidues = CudaArray::create<int2>(cu, max((int) particlesInResiduesVec.size(), 1), "drudeParticlesInResidues");
    residueMembers = CudaArray::create<int>(cu, max((int) residueMembersVec.size(), 1), "drudeResidueMembers");
    kineticEnergyBuffer = CudaArray::create<double>(cu, cu.getNumThreadBlocks()*CudaContext::ThreadBlockSize*(numTempGroups+2), "drudeKineticEnergyBuffer");
    cout << "numTrheadBlocks : " << cu.getNumThreadBlocks() << " ThreadBlockSize : " << CudaContext::ThreadBlockSize;
    cout << "Multiplied to : " << cu.getNumThreadBlocks()*CudaContext::ThreadBlockSize*(numTempGroups+2) << "numthreads \n";
    kineticEnergies = CudaArray::create<double>(cu, numTempGroups+2, "kineticEnergies");
    vscaleFactors = CudaArray::create<double>(cu, max((int) vscaleFactorsVec.size(), 1), "drudeScaleFactors");

    if (cu.getUseDoublePrecision() || cu.getUseMixedPrecision()) {
        comVelm = CudaArray::create<double4>(cu, max(numResidues, 1), "drudeComVelm");
    }
    else {
        comVelm = CudaArray::create<float4>(cu, max(numResidues, 1), "drudeComVelm");
    }

        
    if (particlesInResiduesVec.size() > 0)
        particlesInResidues->upload(particlesInResiduesVec);
    cu.addReorderListener(new TGNHReorderListener(reorderDirty));
    refreshAtomMapping();

    // reduce real d.o.f by number of constraints, and 3 if CMMotion remove is true
    for (int i = 0; i < system.getNumConstraints(); i++) {
        int p,p1,tg,tg1;
        double distance;
        system.getConstraintParameters(i, p, p1, distance);
        integrator.getParticleTempGroup(p, tg);
        integrator.getParticleTempGroup(p1, tg1);
        if (tg != tg1)
            throw OpenMMException("Temperature group of constrained particles must be the same");

        tempGroupDof[tg] -= 1;
    }
    if (integrator.getUseCOMTempGroup()) {
        tempGroupDof[numTempGroups] = 3*integrator.getNumResidues();
    }

    tempGroupDof[numTempGroups+1] = drudeDof;

    // Don't Ignore CM motion removal, which is small relative to the large d.o.f. for condensed phase
    if (integrator.getUseCOMTempGroup()) {
        for (int i = 0; i < system.getNumForces(); i++) {
            if (typeid(system.getForce(i)) == typeid(CMMotionRemover)) {
                cout << "CMMotion removal found, reduce dof by 3\n";
                tempGroupDof[numTempGroups] -= 3;
                break;
            }
        }
    }

    // calculate etaMass
    drudeNkbT = drudeDof * drudekbT;
    double drudeEtaMassUnit = drudekbT * pow(integrator.getDrudeCouplingTime(), 2);  // internal
    double realEtaMassUnit = realkbT * pow(integrator.getCouplingTime(), 2);
    for (int i=0; i < numTempGroups+1; i++) {
        tempGroupNkbT.push_back((tempGroupDof[i] - tempGroupRedMass[i]) * realkbT);
        etaMass[i][0] = (tempGroupDof[i] - tempGroupRedMass[i]) * realEtaMassUnit;
        for (int ich=1; ich < integrator.getNumNHChains(); ich++) {
            etaMass[i][ich] = realEtaMassUnit;
            etaDotDot[i][ich] = (etaMass[i][ich-1] * etaDot[i][ich-1] * etaDot[i][ich-1] - realkbT) / etaMass[i][ich];
        }
    }
    // drude temp group
    int itg = numTempGroups+1;
    tempGroupNkbT.push_back(drudeNkbT);
    etaMass[itg][0] = drudeDof * drudeEtaMassUnit;
    for (int ich=1; ich < integrator.getNumNHChains(); ich++) {
        etaMass[itg][ich] = drudeEtaMassUnit;
        if (integrator.getUseDrudeNHChains()) {
            etaDotDot[itg][ich] = (etaMass[itg][ich-1] * etaDot[itg][ich-1] * etaDot[itg][ich-1] - drudekbT) / etaMass[itg][ich];
        }
    }


    cout << "Initialization finished\n";
    cout << "real T : " << integrator.getTemperature() << ", drude T : " << integrator.getDrudeTemperature() << "\n";
    for (int i=0; i< numTempGroups+1; i++) {
        cout << "real NkbT[" << i << "] : " << tempGroupNkbT[i] << ", etaMass[" << i << "] : " << etaMass[i][0] << "real Dof[" << i << "] : " << tempGroupDof[i] - tempGroupRedMass[i] << "\n";
    }
    cout << "drude NkbT : " << drudeNkbT << "drudeQ0 : " << etaMass[itg][0] << ", drude Dof : " << tempGroupDof[itg] << "\n";
    cout << "Num NH Chain : " << integrator.getNumNHChains() << "\n";
    cout << "Use NH Chain for Drude dof : " << integrator.getUseDrudeNHChains() << "\n";
    cout << "Use COM Temperature group : " << integrator.getUseCOMTempGroup() << "\n";
    cout << "real couplingTime : " << integrator.getCouplingTime() << "\n";
    cout << "drude couplingTime : " << integrator.getDrudeCouplingTime() << "\n";
//    cout << "pair Particles[0].x : " << pairParticleVec[0].x << "\n";
//    cout << "pair Particles[0].y : " << pairParticleVec[0].y << "\n";

    // extra dummy chain which will always have etaDot = 0

    // Create kernels.
    int elementSize = (cu.getUseDoublePrecision() || cu.getUseMixedPrecision() ? sizeof(double) : sizeof(float));
    cout << "ElementSize : " << elementSize << ", double : " << sizeof(double) << ", float : " << sizeof(float) << "\n";
    
    map<string, string> defines;
    defines["NUM_ATOMS"] = cu.intToString(cu.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = cu.intToString(cu.getPaddedNumAtoms());
    defines["NUM_NORMAL_PARTICLES"] = cu.intToString(normalParticleVec.size());
    defines["NUM_RESIDUES"] = cu.intToString(numResidues);
    defines["NUM_TEMP_GROUPS"] = cu.intToString(numTempGroups);
    defines["NUM_PAIRS"] = cu.intToString(pairParticleVec.size());
    defines["WORK_GROUP_SIZE"] = cu.intToString(CudaContext::ThreadBlockSize);
    cout << "NUM_ATOMS : " << cu.getNumAtoms() << ", PADDED_NUM_ATOMS : " << cu.getPaddedNumAtoms() << ", NUM_NORMAL_PARTICLES : " << normalParticleVec.size() << ", NUM_PAIRS : " << pairParticleVec.size() << ", WORK_GROUP_SIZE : " << CudaContext::ThreadBlockSize << ", cu.ThreadBlockSize " << cu.ThreadBlockSize << ", NUM_TEMP_GROUPS : " << numTempGroups << "\n";
    //defines["NUM_DRUDE_STEPS"] = cu.intToString(numDrudeSteps);
    map<string, string> replacements;
    CUmodule module = cu.createModule(CudaDrudeTGNHKernelSources::vectorOps+CudaDrudeTGNHKernelSources::drudeTGNH, defines, "");
//    kernelKE = cu.getKernel(module, "computeDrudeTGNHKineticEnergies");
//    kernelKESum = cu.getKernel(module, "sumDrudeKineticEnergies");
    kernelKE = cu.getKernel(module, "computeNormalizedKineticEnergies");
    kernelKESum = cu.getKernel(module, "sumNormalizedKineticEnergies");
    kernelCOMVel = cu.getKernel(module, "calcCOMVelocities");
    kernelChain = cu.getKernel(module, "integrateDrudeTGNHChain");
    kernelVel = cu.getKernel(module, "integrateDrudeTGNHVelocities");
    kernelPos = cu.getKernel(module, "integrateDrudeTGNHPositions");
    hardwallKernel = cu.getKernel(module, "applyHardWallConstraints");
    prevStepSize = -1.0;
    cout << "Cuda Modules are created\n" << flush;
}

void CudaIntegrateDrudeTGNHStepKernel::refreshAtomMapping() {
    if (!*reorderDirty)
        return;
    const vector<int>& order = cu.getAtomIndex(); // GPU index -> System index
    int numAtoms = cu.getNumAtoms();
    if (lastAtomOrder.size() == (size_t) numAtoms &&
            std::equal(lastAtomOrder.begin(), lastAtomOrder.end(), order.begin())) {
        *reorderDirty = false;
        return;
    }

    // Keep the original molecule and pair lists in System order.  Only the
    // device arrays need to follow OpenMM's current GPU particle ordering.
    vector<int> inverse(numAtoms), groups(numAtoms), residues(numAtoms);
    vector<int> normal(normalParticleVec.size()), members(residueMembersVec.size());
    vector<int2> pairs(pairParticleVec.size());
    for (int i = 0; i < numAtoms; i++) {
        inverse[order[i]] = i;
        groups[i] = particleTempGroupVec[order[i]];
        residues[i] = particleResIdVec[order[i]];
    }
    for (int i = 0; i < normal.size(); i++)
        normal[i] = inverse[normalParticleVec[i]];
    for (int i = 0; i < pairs.size(); i++)
        pairs[i] = make_int2(inverse[pairParticleVec[i].x], inverse[pairParticleVec[i].y]);
    for (int i = 0; i < members.size(); i++)
        members[i] = inverse[residueMembersVec[i]];

    if (!normal.empty())
        normalParticles->upload(normal);
    if (!pairs.empty())
        pairParticles->upload(pairs);
    if (!groups.empty()) {
        particleTempGroup->upload(groups);
        particleResId->upload(residues);
    }
    if (!members.empty())
        residueMembers->upload(members);
    lastAtomOrder.assign(order.begin(), order.begin()+numAtoms);
    *reorderDirty = false;
}

void CudaIntegrateDrudeTGNHStepKernel::execute(ContextImpl& context, const DrudeTGNHIntegrator& integrator) {
    cu.setAsCurrent();
    CudaIntegrationUtilities& integration = cu.getIntegrationUtilities();
    int numAtoms = cu.getNumAtoms();
    int    numTempGroups = integrator.getNumTempGroups();
    
    // Compute integrator coefficients.
    
    double stepSize = integrator.getStepSize();
    //cout << "stepSize : " << stepSize << "\n";

    double fscale = 0.5*stepSize/(double) 0x100000000;
    double vscaleDrude = 1.0;
    double fscaleDrude = fscale;
    double maxDrudeDistance = integrator.getMaxDrudeDistance();
    double hardwallscaleDrude = sqrt(BOLTZ*integrator.getDrudeTemperature());
    if (stepSize != prevStepSize) {
        if (cu.getUseDoublePrecision() || cu.getUseMixedPrecision()) {
            double2 ss = make_double2(0, stepSize);
            integration.getStepSize().upload(&ss);
        }
        else {
            float2 ss = make_float2(0, (float) stepSize);
            integration.getStepSize().upload(&ss);
        }
        prevStepSize = stepSize;
    }
    
    // Create appropriate pointer for the precision mode.
    
    float fscaleFloat = (float) fscale;
    float vscaleDrudeFloat = (float) vscaleDrude;
    float fscaleDrudeFloat = (float) fscaleDrude;
    float maxDrudeDistanceFloat =(float) maxDrudeDistance;
    float hardwallscaleDrudeFloat = (float) hardwallscaleDrude;
    void *fscalePtr, *vscaleDrudePtr, *fscaleDrudePtr, *maxDrudeDistancePtr, *hardwallscaleDrudePtr;
    if (cu.getUseDoublePrecision() || cu.getUseMixedPrecision()) {
        fscalePtr = &fscale;
        vscaleDrudePtr = &vscaleDrude;
        fscaleDrudePtr = &fscaleDrude;
        maxDrudeDistancePtr = &maxDrudeDistance;
        hardwallscaleDrudePtr = &hardwallscaleDrude;
    }
    else {
        fscalePtr = &fscaleFloat;
        vscaleDrudePtr = &vscaleDrudeFloat;
        fscaleDrudePtr = &fscaleDrudeFloat;
        maxDrudeDistancePtr = &maxDrudeDistanceFloat;
        hardwallscaleDrudePtr = &hardwallscaleDrudeFloat;
    }

    // Reordering can invalidate both the force buffer and particle mappings.
    // Refresh them before the first thermostat kernel reads particle indices.
    if (*reorderDirty || cu.getAtomsWereReordered())
        context.calcForcesAndEnergy(true, false);
    refreshAtomMapping();

    // First half of velocity + thermostat integration.
    vscaleFactorsVec = propagateNHChain(context, integrator);
    vscaleFactors->upload(vscaleFactorsVec);
    //assignVscaleFactors();
    //vscaleDrude = tempGroupVscaleFactors[numTempGroups+1];
    //vscaleDrudeFloat = (float) vscaleDrude;
    //cout << "vscaleDrude at NHChain : " << vscaleDrude << "\n";

    //cout << "vscale : " << vscale << ", vscaleDrude : " << vscaleDrude << "\n";

    bool updatePosDelta = false;
    void *updatePosDeltaPtr = &updatePosDelta;
    void* argsChain[] = {&cu.getVelm().getDevicePointer(), &comVelm->getDevicePointer(),
            &particleResId->getDevicePointer(), &normalParticles->getDevicePointer(), &pairParticles->getDevicePointer(), &particleTempGroup->getDevicePointer(), &vscaleFactors->getDevicePointer()};
    cu.executeKernel(kernelChain, argsChain, numAtoms);

    // Call the first half of velocity integration kernel. (both thermostat and actual velocity update)
    updatePosDelta = true;
    void* argsVel[] = {&cu.getVelm().getDevicePointer(), &cu.getForce().getDevicePointer(), &integration.getPosDelta().getDevicePointer(),
            &normalParticles->getDevicePointer(), &pairParticles->getDevicePointer(), &integration.getStepSize().getDevicePointer(),
            fscalePtr, fscaleDrudePtr, updatePosDeltaPtr};
    cu.executeKernel(kernelVel, argsVel, numAtoms);

    // Apply position constraints.
    integration.applyConstraints(integrator.getConstraintTolerance());

    // Call the position integration kernel.
    CUdeviceptr posCorrection = (cu.getUseMixedPrecision() ? cu.getPosqCorrection().getDevicePointer() : 0);
    void* argsPos[] = {&cu.getPosq().getDevicePointer(), &posCorrection, &integration.getPosDelta().getDevicePointer(),
            &cu.getVelm().getDevicePointer(), &integration.getStepSize().getDevicePointer()};
    cu.executeKernel(kernelPos, argsPos, numAtoms);
    
    // Apply hard wall constraints.
    if (maxDrudeDistance > 0) {
        void* hardwallArgs[] = {&cu.getPosq().getDevicePointer(), &posCorrection, &cu.getVelm().getDevicePointer(),
                &pairParticles->getDevicePointer(), &integration.getStepSize().getDevicePointer(), maxDrudeDistancePtr, hardwallscaleDrudePtr};
        cu.executeKernel(hardwallKernel, hardwallArgs, pairParticles->getSize());
    }
    integration.computeVirtualSites();

    // Calculate the force from updated position
    context.calcForcesAndEnergy(true, false);
    // Force evaluation can itself trigger a reorder.
    refreshAtomMapping();
 

    // Call the second half of velocity integration kernel. (actual velocity update only)
    updatePosDelta = false;
    void* argsVel2[] = {&cu.getVelm().getDevicePointer(), &cu.getForce().getDevicePointer(), &integration.getPosDelta().getDevicePointer(),
            &normalParticles->getDevicePointer(), &pairParticles->getDevicePointer(), &integration.getStepSize().getDevicePointer(),
            fscalePtr, fscaleDrudePtr, updatePosDeltaPtr};
    cu.executeKernel(kernelVel, argsVel2, numAtoms);

    // Apply velocity constraints
    integration.applyVelocityConstraints(integrator.getConstraintTolerance());

    // Second half of thermostat integration.
    vscaleFactorsVec = propagateNHChain(context, integrator);
    vscaleFactors->upload(vscaleFactorsVec);
    //assignVscaleFactors();
    //vscaleDrude = tempGroupVscaleFactors[numTempGroups+1];
    //vscaleDrudeFloat = (float) vscaleDrude;
    //cout << "vscaleDrude at NHChain : " << vscaleDrude << "\n";

    // Call the second half of velocity integration kernel. (Nose-Hoover chain thermostat update only)
    cu.executeKernel(kernelChain, argsChain, numAtoms);

    // Update the time and step count.
    cu.setTime(cu.getTime()+stepSize);
    cu.setStepCount(cu.getStepCount()+1);
    cu.reorderAtoms();
}

/* ----------------------------------------------------------------------
   assign and upload vscale factors for each particles to the cuda array
------------------------------------------------------------------------- */
void CudaIntegrateDrudeTGNHStepKernel::assignVscaleFactors() {
    if (cu.getUseDoublePrecision() || cu.getUseMixedPrecision()) {
        vector<double> vscaleFactorsVec;
        for (int i=0; i < tempGroupVscaleFactors.size(); i++) {
            vscaleFactorsVec.push_back(tempGroupVscaleFactors[i]);
        }
        vscaleFactors->upload(vscaleFactorsVec);
    }
    else {
        vector<float> vscaleFactorsVec;
        for (int i=0; i < tempGroupVscaleFactors.size(); i++) {
            vscaleFactorsVec.push_back((float) tempGroupVscaleFactors[i]);
        }
        vscaleFactors->upload(vscaleFactorsVec);
    }
}

/* ----------------------------------------------------------------------
   perform half-step update of chain thermostat variables
------------------------------------------------------------------------- */
std::vector<double> CudaIntegrateDrudeTGNHStepKernel::propagateNHChain(ContextImpl& context, const DrudeTGNHIntegrator& integrator) {
    int numAtoms = cu.getNumAtoms();

    double stepSize = integrator.getStepSize();
    int    numDrudeSteps = integrator.getDrudeStepsPerRealStep();
    int    numTempGroups = integrator.getNumTempGroups();
    int    numResidues   = integrator.getNumResidues();
    double dtc = stepSize/numDrudeSteps;
    double dtc2 = dtc/2.0;
    double dtc4 = dtc/4.0;
    double dtc8 = dtc/8.0;


    vscaleFactorsVec = vector<double>(numTempGroups+2, 1.0);
    vector<double> kineticEnergiesVec(numTempGroups+2,0.0);
    vector<double> kineticEnergiesVec2(numTempGroups+2,0.0);
//    timespec t0,t1,t2,t3;
//    clock_gettime(CLOCK_REALTIME, &t0); // Works on Linux
//
//    // Compute kinetic energies of each degree of freedom.
//    cu.clearBuffer(*normalKEBuffer);
//    cu.clearBuffer(*realKEBuffer);
//    cu.clearBuffer(*drudeKEBuffer);
//    void* argsKE[] = {&cu.getVelm().getDevicePointer(),
//            &normalParticles->getDevicePointer(), &pairParticles->getDevicePointer(), &normalKEBuffer->getDevicePointer(),
//            &realKEBuffer->getDevicePointer(), &drudeKEBuffer->getDevicePointer()};
//    cu.executeKernel(kernelKE, argsKE, numAtoms);
//
//    void* argsKESum[] = {&normalKEBuffer->getDevicePointer(), &realKEBuffer->getDevicePointer(), &drudeKEBuffer->getDevicePointer(),
//            &kineticEnergies->getDevicePointer()};
//    cu.executeKernel(kernelKESum, argsKESum, CudaContext::ThreadBlockSize, CudaContext::ThreadBlockSize);
//
//    kineticEnergies->download(kineticEnergiesVec);
//    cout << "kineticEnergiesVec : " << kineticEnergiesVec[0] << ", " << kineticEnergiesVec[1] << "\n";
//    cout << "Before NHChain real T : " << kineticEnergiesVec[0]/noseHooverDof.x/BOLTZ << ", drude T : " << kineticEnergiesVec[1]/noseHooverDof.y/BOLTZ << "\n";

    bool useCOMGroup = integrator.getUseCOMTempGroup();
    void *useCOMTempGroupPtr = &useCOMGroup;
    void* argsCOMVel[] = {&cu.getVelm().getDevicePointer(),
            &particlesInResidues->getDevicePointer(), &residueMembers->getDevicePointer(),
            &comVelm->getDevicePointer(),useCOMTempGroupPtr};

    cu.executeKernel(kernelCOMVel, argsCOMVel, numResidues);

    // Calculate relative velocities in the KE and scaling kernels instead of
    // writing and rereading a separate normalized velocity array.
    // Run kinetic energy calculations in the CUDA kernel
    // Only the launched threads initialize kinetic energy buffer entries.
    // Reduce that range, not the full capacity of the allocated buffer.
    int blockSize = CudaContext::ThreadBlockSize;
    // The KE kernel loops independently over molecules, normal particles,
    // and Drude pairs. Threads beyond the largest workload only write zeros.
    int workSize = max(numResidues, max((int) normalParticleVec.size(), (int) pairParticleVec.size()));
    int blocks = min(cu.getNumThreadBlocks(), (workSize+blockSize-1)/blockSize);
    int bufferSize = blocks*blockSize*(numTempGroups+2);
    void* argsKE[] = {&comVelm->getDevicePointer(), &cu.getVelm().getDevicePointer(),
            &particleResId->getDevicePointer(), &particleTempGroup->getDevicePointer(),
            &normalParticles->getDevicePointer(), &pairParticles->getDevicePointer(), &kineticEnergyBuffer->getDevicePointer()};
    cu.executeKernel(kernelKE, argsKE, blocks*blockSize, blockSize);

    void* argsKESum[] = {&kineticEnergyBuffer->getDevicePointer(), &kineticEnergies->getDevicePointer(),&bufferSize};
    cu.executeKernel(kernelKESum, argsKESum, cu.ThreadBlockSize, cu.ThreadBlockSize, cu.ThreadBlockSize* kineticEnergyBuffer->getElementSize());

    kineticEnergies->download(kineticEnergiesVec);

    // save kinetic energy to the KESum
    KESum = 0.0;
    for (int i =0; i < (int) kineticEnergiesVec.size(); i++) {
        KESum += kineticEnergiesVec[i];
    }
    KESum = 0.5*KESum;

//    vector<double4> comVelmVec(numResidues);
//    comVelm->download(comVelmVec);
//    // Historical diagnostic: requires the pre-fusion normalized velocity buffer.
//    vector<double4> normVelmVec(numAtoms);
//    normVelm->download(normVelmVec);
//    for (int i = 0; i < numResidues; i++) {
//        Vec3 molVel = Vec3(comVelmVec[i].x,comVelmVec[i].y,comVelmVec[i].z);
//        kineticEnergiesVec[numTempGroups] += (molVel.dot(molVel))/comVelmVec[i].w;
//    }
//
//    // Add kinetic energy of ordinary particles.
//    for (int i = 0; i < (int) normalParticleVec.size(); i++) {
//        int index = normalParticleVec[i];
//        Vec3 normVel = Vec3(normVelmVec[index].x,normVelmVec[index].y,normVelmVec[index].z);
//        if (normVelmVec[index].w != 0) {
//            kineticEnergiesVec[particleTempGroupVec[index]] += (normVel.dot(normVel))/normVelmVec[index].w;
//        }
//    }
//
//    // Add kinetic energy of Drude particle pairs.
//    //cout << "num normal particles : " << normalParticleVec.size() << "\n";
//    //cout << "num pair particles : " << (int) pairParticleVec.size() << "\n";
//    for (int i = 0; i < (int) pairParticleVec.size(); i++) {
//        int p1 = pairParticleVec[i].x;
//        int p2 = pairParticleVec[i].y;
//        Vec3 normVel1 = Vec3(normVelmVec[p1].x,normVelmVec[p1].y,normVelmVec[p1].z);
//        Vec3 normVel2 = Vec3(normVelmVec[p2].x,normVelmVec[p2].y,normVelmVec[p2].z);
//        //double m1 = context.getSystem().getParticleMass(p1);
//        //double m2 = context.getSystem().getParticleMass(p2);
//        double m1 = 1.0/normVelmVec[p1].w;
//        double m2 = 1.0/normVelmVec[p2].w;
//        double totalMass = m1+m2;
//        double reducedMass = m1*m2/totalMass;
//        double mass1fract = m1/totalMass;
//        double mass2fract = m2/totalMass;
//        Vec3 cmVel = normVel1*mass1fract+normVel2*mass2fract;
//        Vec3 relVel = normVel1-normVel2;
//        kineticEnergiesVec[particleTempGroupVec[p1]] += (cmVel.dot(cmVel))*totalMass;
//        kineticEnergiesVec[numTempGroups+1] += (relVel.dot(relVel))*reducedMass;
//    }
//    cout << "KEREAL : " << kineticEnergiesVec[0] << ", KECOM : " << kineticEnergiesVec[numTempGroups] << ", KEDRUDE : " << kineticEnergiesVec[numTempGroups+1] << "\n";
//    cout << "KEREAL2 : " << kineticEnergiesVec2[0] << ", KECOM2 : " << kineticEnergiesVec2[numTempGroups] << ", KEDRUDE2 : " << kineticEnergiesVec2[numTempGroups+1] << "\n";

//    for (int i = 0; i < vscaleFactorsVec.size(); i++) {
//        cout << "vscale factor[" << i << "] : " << vscaleFactorsVec[i] << "\n";
//        cout << "KE" << i << " : " << kineticEnergiesVec[i] << ", tempnkbt : " << tempGroupNkbT[i] << ", kediff : " << kineticEnergiesVec[i] - tempGroupNkbT[i] << "\n";
//    }
    

//    cout << "outer calc normal : " << normalKE << ", real : " << realKE << "\n";
//    cout << "kineticeEnergies : " << normalKE+realKE << ", " << drudeKE << "\n";
//    cout << "Before NHChain real T : " << (normalKE+realKE)/noseHooverDof.x/BOLTZ << ", drude T : " << drudeKE/noseHooverDof.y/BOLTZ << "\n";

//    clock_gettime(CLOCK_REALTIME, &t3); // Works on Linux
//    cout << "duration : " <<  (t3.tv_nsec - t2.tv_nsec ) << '\n';

//    clock_gettime(CLOCK_REALTIME, &t1); // Works on Linux
//    cout << "duration : " <<  (t1.tv_nsec - t0.tv_nsec ) << '\n';


    // Calculate scaling factor for velocities using multiple Nose-Hoover chain thermostat scheme
    vector<double> expfac(numTempGroups+2, 1.0);
    for (int itg = 0; itg < numTempGroups+1; itg++) {
        if (etaMass[itg][0]>0) {
            etaDotDot[itg][0] = (kineticEnergiesVec[itg] - tempGroupNkbT[itg]) / etaMass[itg][0];
        }
        //cout << "itg : " << itg << ", etaDotDot : " << etaDotDot[itg][0] << ", etaDot : " << etaDot[itg][0] << "\n";
        for (int iter = 0; iter < numDrudeSteps; iter++) {
            for (int i = integrator.getNumNHChains()-1; i >= 0; i--) {
                expfac[itg] = exp(-dtc8 * etaDot[itg][i+1]);
                etaDot[itg][i] *= expfac[itg];
                etaDot[itg][i] += etaDotDot[itg][i] * dtc4;
                etaDot[itg][i] *= expfac[itg];
            }

            vscaleFactorsVec[itg] *= exp(-dtc2 * etaDot[itg][0]);
            kineticEnergiesVec[itg] *= exp(-dtc * etaDot[itg][0]);
            for (int i = 0; i < integrator.getNumNHChains(); i++) {
                eta[itg][i] += dtc2 * etaDot[itg][i];
            }

            if (etaMass[itg][0]>0) {
                etaDotDot[itg][0] = (kineticEnergiesVec[itg] - tempGroupNkbT[itg]) / etaMass[itg][0];
            }

            etaDot[itg][0] *= expfac[itg];
            etaDot[itg][0] += etaDotDot[itg][0] * dtc4;
            etaDot[itg][0] *= expfac[itg];
            for (int i = 1; i < integrator.getNumNHChains(); i++) {
                expfac[itg] = exp(-dtc8 * etaDot[itg][i+1]);
                etaDot[itg][i] *= expfac[itg];
                etaDotDot[itg][i] = (etaMass[itg][i-1] * etaDot[itg][i-1] * etaDot[itg][i-1] - realkbT) / etaMass[itg][i];
                etaDot[itg][i] += etaDotDot[itg][i] * dtc4;
                etaDot[itg][i] *= expfac[itg];
            }
        }
        //cout << "itg : " << itg << ", etaDotDot : " << etaDotDot[itg][0] << ", etaDot : " << etaDot[itg][0] << ", dtc2 : " << dtc2 << ", scale : " << exp(-dtc2 * etaDot[itg][0]) << "\n";
    }

    int itg = numTempGroups+1;
//    for (int i = 0; i < numTempGroups+1; i++) {
//        cout << "KE" << i << " : " << kineticEnergiesVec[i] << "\n";
//    }
//    for (int i = 0; i < vscaleFactorsVec.size(); i++) {
//        cout << "vscale factor[" << i << "] : " << vscaleFactorsVec[i] << "\n";
//        cout << "KE" << i << " : " << kineticEnergiesVec[i] << ", tempnkbt : " << tempGroupNkbT[i] << ", kediff : " << kineticEnergiesVec[i] - tempGroupNkbT[i] << "\n";
//    }
    etaDotDot[itg][0] = (kineticEnergiesVec[itg] - tempGroupNkbT[itg]) / etaMass[itg][0];
    for (int iter = 0; iter < numDrudeSteps; iter++) {
        if (integrator.getUseDrudeNHChains()) {
            for (int i = integrator.getNumNHChains()-1; i > 0; i--) {
                expfac[itg] = exp(-dtc8 * etaDot[itg][i+1]);
                etaDot[itg][i] *= expfac[itg];
                etaDot[itg][i] += etaDotDot[itg][i] * dtc4;
                etaDot[itg][i] *= expfac[itg];
            }
        }
        expfac[itg] = exp(-dtc8 * etaDot[itg][1]);
        etaDot[itg][0] *= expfac[itg];
        etaDot[itg][0] += etaDotDot[itg][0] * dtc4;
        etaDot[itg][0] *= expfac[itg];

        vscaleFactorsVec[itg] *= exp(-dtc2 * etaDot[itg][0]);
        kineticEnergiesVec[itg] *= exp(-dtc * etaDot[itg][0]);

        eta[itg][0] += dtc2 * etaDot[itg][0];
        if (integrator.getUseDrudeNHChains()) {
            for (int i = 1; i < integrator.getNumNHChains(); i++) {
                eta[itg][i] += dtc2 * etaDot[itg][i];
            }
        }
        etaDotDot[itg][0] = (kineticEnergiesVec[itg] - tempGroupNkbT[itg]) / etaMass[itg][0];
        etaDot[itg][0] *= expfac[itg];
        etaDot[itg][0] += etaDotDot[itg][0] * dtc4;
        etaDot[itg][0] *= expfac[itg];
        if (integrator.getUseDrudeNHChains()) {
            for (int i = 1; i < integrator.getNumNHChains(); i++) {
                expfac[itg] = exp(-dtc8 * etaDot[itg][i+1]);
                etaDot[itg][i] *= expfac[itg];
                etaDotDot[itg][i] = (etaMass[itg][i-1] * etaDot[itg][i-1] * etaDot[itg][i-1] - drudekbT) / etaMass[itg][i];
                etaDot[itg][i] += etaDotDot[itg][i] * dtc4;
                etaDot[itg][i] *= expfac[itg];
            }
        }
    }
        //cout << "itg : " << itg << ", etaDotDot : " << etaDotDot[itg][0] << ", etaDot : " << etaDot[itg][0] << ", dtc2 : " << dtc2 << ", scale : " << exp(-dtc2 * etaDot[itg][0]) << "\n";


//    for (int i = 0; i < vscaleFactorsVec.size(); i++) {
//        cout << "vscale factor[" << i << "] : " << vscaleFactorsVec[i] << "\n";
//    }
//    cout << "After NHChain real T : " << kineticEnergiesVec[0]/noseHooverDof.x/BOLTZ << ", drude T : " << kineticEnergiesVec[1]/noseHooverDof.y/BOLTZ << "\n";
    return vscaleFactorsVec;
//std::make_tuple(vscale, vscaleDrude, vscaleCenter);
}

double CudaIntegrateDrudeTGNHStepKernel::computeKineticEnergy(ContextImpl& context, const DrudeTGNHIntegrator& integrator, bool isKESumValid) {
    // The cached thermostat kinetic energy precedes the final velocity scaling.
    // Report the kinetic energy of the current full-step velocities instead.
    cu.setAsCurrent();
    KESum = cu.getIntegrationUtilities().computeKineticEnergy(0);

    return KESum;  
    //return cu.getIntegrationUtilities().computeKineticEnergy(0);
    //return cu.getIntegrationUtilities().computeKineticEnergy(0.5*integrator.getStepSize());
}
