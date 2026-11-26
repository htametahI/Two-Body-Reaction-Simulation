#include "G4Colour.hh"
#include "G4NistManager.hh"
#include "G4SDManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VisAttributes.hh"
#include "G4PhysicalVolumeStore.hh"
#include "G4VSolid.hh"

#include "construction.hh"
#include "s3.hh"
#include "tig.hh"
#include "tigbgo.hh"
#include "Apparatus8piVacuumChamber.hh"
#include "DetectionSystemGriffin.hh"
#include "mode.hh"

#include <string>

// constructor
DetectorConstruction::DetectorConstruction()
    : fSiDeadLayerThickness(730 * nm), fLiFThickness(1.9 * um),
      fCThickness(0.245 * um), fTargetRadius(5.0 * mm),
      fTargetZOffset(0.25 * mm), fS3RingCount(24),
      fS3InnerRadius(11.0 * mm), fS3OuterRadius(35.0 * mm),
      fS3Thickness(308.0 * um), fS3DistanceFromTargetCenter(31.0 * mm),
      fSourceHolderThickness(1.0 * mm), fSourceHolderRadius((25.4/2.) * mm),
      fSourceHolderZOffset(0. * mm) {

  // Define materials and suppressed parameters
	DefineMaterials();
  DefineSuppressedParameters();

  // Tigress (Griffin)
  fGriffinDetectorsMapIndex = 0;
	for(G4int i = 0; i < 16; ++i) {
		fGriffinDetectorsMap[i] = 0;
		for(G4int j = 0; j < 4; ++j) {
			fGriffinDeadLayer[i][j] = -1;
		}
	}
}

void PlaceLayer(G4String name, G4Material *mat, G4double thickness,
                G4double targetRadius, G4double zCenter,
                G4LogicalVolume *logicWorld, G4VisAttributes *vis) {
  G4Tubs *solid = new G4Tubs(name + "_solid", 0.0, targetRadius, thickness / 2,
                             0.0, 360.0 * deg);
  G4LogicalVolume *logic = new G4LogicalVolume(solid, mat, name + "_logic");
  logic->SetVisAttributes(vis);
  new G4PVPlacement(nullptr, G4ThreeVector(0., 0., zCenter), logic,
                    name + "_phys", logicWorld, false, 0, true);
}

// implementing the method  in Detectorconstruction, it should return a
// PhysicalVolume pointer
G4VPhysicalVolume *DetectorConstruction::Construct() {
  G4NistManager *nist = G4NistManager::Instance();
  // use near vaccum as world volume:
  G4Material *worldMat = nist->FindOrBuildMaterial("G4_Galactic");

  // world volume:
  G4double worldSize = 2.5 * m;
  G4Box *solidWorld = new G4Box("solidWorld", worldSize, worldSize, worldSize);
  fLogicWorld =
      new G4LogicalVolume(solidWorld, worldMat, "logicWorld");
  G4VPhysicalVolume *physWorld =
      new G4PVPlacement(nullptr, G4ThreeVector(0., 0., 0.), fLogicWorld,
                        "physWorld", nullptr, false, 0, true);

  // ========================== TARGET CHAMBER =============================
  // Reference: Appratus8piVacuumChamber.cc from GriffinCollaboration detectorSimulations_v10
  Apparatus8piVacuumChamber *chamber = new Apparatus8piVacuumChamber();
  chamber->Build(fLogicWorld);

  // Downstream = +ve Z
  G4double targetCenterZ = 0.; // Used for S3 detector placement

  if(gSimulationMode == SimulationMode::Prepare || gSimulationMode == SimulationMode::Reaction){
    // target: change for your experiment
    G4Material *LiF = nist->FindOrBuildMaterial("G4_LITHIUM_FLUORIDE");
    G4Material *C = nist->FindOrBuildMaterial("G4_C");

    //  =============================== TARGET ==============================
    // Change geometry dimensions in the constructor initializer list.
    
    const G4double lifThickness = fLiFThickness;
    const G4double cThickness = fCThickness;
    const G4double targetRadius = fTargetRadius;
    const G4double zoffset = fTargetZOffset;
    
    G4double lifCenter = zoffset + lifThickness / 2;
    G4double cCenter = zoffset + lifThickness + cThickness / 2;

    const G4double targetThickness = lifThickness + cThickness; 
    targetCenterZ = zoffset + 0.5 * targetThickness;

    auto *lifVis = new G4VisAttributes(G4Colour(0.2, 1.0, 0.4, 0.45));
    lifVis->SetForceSolid(true);

    auto* cVis = new G4VisAttributes(G4Colour(1.0, 0.2, 0.7, 0.6));
    cVis->SetForceSolid(true);

    PlaceLayer("LiF", LiF, lifThickness, targetRadius, lifCenter, fLogicWorld, lifVis);
    PlaceLayer("C", C, cThickness, targetRadius, cCenter, fLogicWorld, cVis);
  }
  else if(gSimulationMode == SimulationMode::Source){
    //  =============================== SOURCE ==============================

    // Source holder
    G4Material *Al = nist->FindOrBuildMaterial("G4_Al");
    const G4double holderThickness = fSourceHolderThickness;
    const G4double holderRadius = fSourceHolderRadius;
    const G4double zoffset = fSourceHolderZOffset;

    const G4double holderCenter = zoffset;

    auto *holderVis = new G4VisAttributes(G4Colour(0.5, 0.5, 0.5, 0.5));
    holderVis->SetForceSolid(true);

    PlaceLayer("SourceHolder", Al, holderThickness, holderRadius, holderCenter, fLogicWorld, holderVis);
  }

  // ========================== DETECTORS =============================

  G4Material *Si = nist->FindOrBuildMaterial("G4_Si");
  auto *siVis = new G4VisAttributes(G4Colour(0.2, 0.6, 1.0, 0.45));
  siVis->SetForceSolid(true);

  // ========================== S3 =============================
  fS3RingLogicals.clear();
  const G4int S3RingCount = fS3RingCount;
  const G4double S3InnerRadius = fS3InnerRadius;
  const G4double S3OuterRadius = fS3OuterRadius;
  const G4double s3Thickness = fS3Thickness;
  const G4double siThickness = fSiDeadLayerThickness;
  const G4double s3Z = targetCenterZ - fS3DistanceFromTargetCenter;
  const G4double ringWidth = (S3OuterRadius - S3InnerRadius) / S3RingCount;
  G4double siCenter = s3Z + s3Thickness / 2.0 + siThickness / 2.0; 
  auto *s3Vis = new G4VisAttributes(G4Colour(0.1, 0.7, 1.0, 0.35));
  s3Vis->SetForceSolid(true);
  auto *deadLayerVis = new G4VisAttributes(G4Colour(0.8, 0.8, 0.8, 0.35));
  deadLayerVis->SetForceSolid(true);

  auto *solidS3DeadLayer =
    new G4Tubs("s3DeadLayer_solid",
               S3InnerRadius,
               S3OuterRadius,
               siThickness / 2.0,
               0.0 * deg,
               360.0 * deg);

  auto *logicS3DeadLayer =
    new G4LogicalVolume(solidS3DeadLayer, Si, "s3DeadLayer_logic");

  logicS3DeadLayer->SetVisAttributes(deadLayerVis);

  new G4PVPlacement(nullptr,
                  G4ThreeVector(0.0, 0.0, siCenter),
                  logicS3DeadLayer,
                  "s3DeadLayer_phys",
                  fLogicWorld,
                  false,
                  0,
                  true);

  for (G4int ringID = 0; ringID < S3RingCount; ringID++) {
    const G4double ringInnerRadius = S3InnerRadius + ringID * ringWidth;
    const G4double ringOuterRadius = ringInnerRadius + ringWidth;

    G4Tubs *solidRing =
        new G4Tubs("s3Ring_solid_" + std::to_string(ringID), ringInnerRadius,
                   ringOuterRadius, s3Thickness / 2.0, 0.0 * deg, 360 * deg);

    G4LogicalVolume *logicRing = new G4LogicalVolume(
        solidRing, Si, "s3Ring_logic_" + std::to_string(ringID));
    logicRing->SetVisAttributes(s3Vis);
    // access ring number via:
    // preStepPoint->GetTouchableHandle()->GetCopyNumber();

    new G4PVPlacement(nullptr, G4ThreeVector(0.0, 0.0, s3Z), logicRing,
                      "s3Ring_phys_" + std::to_string(ringID), fLogicWorld,
                      false, ringID, true);

    fS3RingLogicals.push_back(logicRing);
  }

  // ========================== TIGRESS =============================
  // Tigress position indices:
  //   1  -  4: Downstream 45 degree (not used in S2223)
  //   5  - 12: Central 90 degree
  //   13 - 16: Upstream 45 degree
  // Downstream = +ive Z 
  // Within each ring, first detector position is at ~ 10 o'clock (viewed from upstream, facing downstream)
  // Detector position numbers increase in clockwise direction
  // e.g for the 90 degrees, facing downstream:
  //
  //  |         | 06 |  | 07 |         |
  //  |  \ 05 \      +Y       / 08 /   |
  //  |               ^                |
  //  |               |                |
  //  |     +X <-  Target              |
  //  |                                |
  //  |                                |
  //  |  / 12 /               \ 09 \   |
  //  |         | 11 |  | 10 |         |
  //

  fTigCrystalLogicals.clear();
  fTigBGOLogicals.clear();
  fUseTigressPositions = true; // false sets gamma-ray detectors to Griffin position

  fDetectorShieldSelect = 1 ; // Include suppressors
	fHevimetSelector = 0 ; // Chooses whether or not to include a hevimet
  G4cout<<"----   Tig Detector FwdBack Position = "<<fGriffinFwdBackPosition/cm<<" cm"<<G4endl;
  
  fTigStart = 5; // First detector to place, downstream 4 detectors not used in S2223 (EMMA needs the space)
  fTigDetCount = 12;   
  AddDetectionSystemGriffinBack(fTigDetCount, fTigStart);
 
  ComputeTigCrystalCenters();
  G4cout << "Computed Tigress crystal centers: " << G4endl;
  G4cout << "det,cry,x_mm,y_mm,z_mm,r_mm,theta_deg,phi_deg"<<G4endl;
  for (std::size_t i=0; i < fTigCrystalCenters.size(); i++){
    if(i >= fTigCrystalLogicals.size() || !fTigCrystalLogicals[i]) continue;
    const G4ThreeVector &c = fTigCrystalCenters[i];
    G4cout << i/4 + fTigStart << "," << i%4 
          << "," << c.x() / mm << "," << c.y() / mm << ","<<c.z()/mm 
          << "," << c.mag()/mm
          << "," << fTigCrystalCenters[i].theta()/deg 
          << "," << fTigCrystalCenters[i].phi()/deg << G4endl;
  }

  return physWorld;
}

void DetectorConstruction::ConstructSDandField() {
  // attach a sensitive detector to each ring:
  auto *sdManager = G4SDManager::GetSDMpointer();
  auto *s3 = new S3("S3", fS3RingCount);
  sdManager->AddNewDetector(s3);
  for (auto *ringLogic : fS3RingLogicals) {
    ringLogic->SetSensitiveDetector(s3);
  }

  auto *tig = new Tig("Tig", fTigCrystalLogicals, fTigCrystalCenters);
  sdManager->AddNewDetector(tig);
  for (auto *cryLogic : fTigCrystalLogicals) {
    if(cryLogic) cryLogic->SetSensitiveDetector(tig);
  }

  auto *bgo = new TigBGO("TigBGO", fTigBGOLogicals);
  sdManager->AddNewDetector(bgo);
  for (auto &bgoLogic : fTigBGOLogicals) bgoLogic.first->SetSensitiveDetector(bgo); 
}

void DetectorConstruction::AddDetectionSystemGriffinBack(G4int ndet, G4int start) {
	if(fLogicWorld == nullptr) {
		Construct();
	}

  G4int detLast = start + ndet - 1;
  if(detLast > 16){
    std::cout << "DetectorConstruction::AddDetectionSystemGriffinBack error: more than 16 Tigress clover detectors requested!" << std::endl;
    return;
  }

	G4int detNum; // detNum used for copy number in DetectorSystemGriffin
	G4int posNum; // posNum used in DetectionSystemGriffin->fCoords 
	G4int config  = 1;

	for(detNum = start; detNum <= detLast; detNum++) {
		posNum = detNum; 

		fGriffinDetectorsMap[fGriffinDetectorsMapIndex] = detNum;
		fGriffinDetectorsMapIndex++;

		DetectionSystemGriffin* pGriffinDLS = new DetectionSystemGriffin(config, fDetectorShieldSelect, fGriffinFwdBackPosition, fHevimetSelector); // Select Forward (0) or Back (1)

		pGriffinDLS->BuildDeadLayerSpecificCrystal(detNum-1);
    for (G4int cry = 0; cry < 4; cry++){
      fTigCrystalLogicals.push_back(pGriffinDLS->GetCrystalLogical(cry));
    }
		pGriffinDLS->PlaceDeadLayerSpecificCrystal(fLogicWorld, detNum-1, posNum-1, fUseTigressPositions) ;
		
    pGriffinDLS->BuildEverythingButCrystals(detNum-1);
    for (auto *lv : pGriffinDLS->GetSuppressorLogicals()){
      fTigBGOLogicals.push_back({lv, detNum});
    }
		pGriffinDLS->PlaceEverythingButCrystals(fLogicWorld, detNum-1, posNum-1, fUseTigressPositions) ;

	}

	fGriffin = true;
}

// Adds single detector
void DetectorConstruction::AddDetectionSystemGriffinBackDetector(G4int ndet) {
	if(fLogicWorld == nullptr) {
		Construct();
	}

	G4int detNum = ndet;
	G4int posNum = ndet;
	G4int config  = 1;

	fGriffinDetectorsMap[fGriffinDetectorsMapIndex] = detNum;
	fGriffinDetectorsMapIndex++;

	DetectionSystemGriffin* pGriffinDLS = new DetectionSystemGriffin(config, fDetectorShieldSelect, fGriffinFwdBackPosition, fHevimetSelector); // Select Forward (0) or Back (1)

	pGriffinDLS->BuildDeadLayerSpecificCrystal(detNum-1);
  for (G4int cry = 0; cry < 4; cry++){
    fTigCrystalLogicals.push_back(pGriffinDLS->GetCrystalLogical(cry));
  }

	pGriffinDLS->PlaceDeadLayerSpecificCrystal(fLogicWorld, detNum-1, posNum-1, fUseTigressPositions) ;
	pGriffinDLS->BuildEverythingButCrystals(detNum-1);
	pGriffinDLS->PlaceEverythingButCrystals(fLogicWorld, detNum-1, posNum-1, fUseTigressPositions) ;

	fGriffin = true;
}

void DetectorConstruction::ComputeTigCrystalCenters() {
  fTigCrystalCenters.assign(fTigCrystalLogicals.size(), G4ThreeVector());

  for (auto *pv : *G4PhysicalVolumeStore::GetInstance()) {
    for (std::size_t i=0; i < fTigCrystalLogicals.size(); i++){
      auto *lv = fTigCrystalLogicals[i];
      if (!lv || pv->GetLogicalVolume() != lv) continue;
      G4ThreeVector pMin, pMax;
      lv->GetSolid()->BoundingLimits(pMin, pMax); 
      const G4ThreeVector local = 0.5 * (pMin + pMax); // center of the solid's bounding box
        // placed directly in the world, so object rotation + translation gives world coordinates
      fTigCrystalCenters[i] = pv->GetObjectRotationValue() * local  + pv->GetTranslation();
    }
  }

}
